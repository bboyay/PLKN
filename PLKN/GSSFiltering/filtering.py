from GSSFiltering.dnn import DNN_KalmanNet_GSS, DNN_SKalmanNet_GSS, KNet_architecture_v2,DNN_CKN
from GSSFiltering.model import GSSModel
from GSSFiltering.TransitionModel import TransitionModel
import configparser
import torch
import torch.nn.functional as F
import math
import torch.nn.init as init
import numpy as np


def angle_normalize(z):
    return torch.atan2(torch.sin(z), torch.cos(z))

def observe_noiseless(sensor_pos,x):
    px, py, pz = x[0], x[1], x[2]
    sx, sy, sz = sensor_pos
    dx = px - sx
    dy = py - sy
    dz = pz - sz

    bearing = torch.atan2(dy, dx)  # 方位角
    r = torch.sqrt(dx ** 2 + dy ** 2 + dz ** 2)  # 距离
    elevation = torch.asin(dz / r)  # 俯仰角

    return torch.stack([bearing, elevation])

class Extended_Kalman_Filter():
    def __init__(self, GSSModel: GSSModel):
        self.x_dim = GSSModel.x_dim
        self.y_dim = GSSModel.y_dim
        self.GSSModel = GSSModel

        self.init_state = GSSModel.init_state
        self.Q = GSSModel.cov_q
        self.R = GSSModel.cov_r


        # self.init_cov =torch.diag(torch.tensor([ 100,  # x位置方差
        #     100,  # y位置方差
        #     25,  # x方向速度方差
        #     25  # y方向速度方差
        # ], dtype=torch.float))
        self.state_history = self.init_state.detach().clone()
        self.init_state = GSSModel.init_state

        self.init_cov = GSSModel.init_cov
        self.reset(clean_history=True)

    def reset(self, clean_history=False):
        self.state_post = self.init_state.detach().clone()
        self.cov_post = self.init_cov.detach().clone()
        self.state_history = torch.cat((self.state_history, self.state_post), axis=1)
        #self.cov_history = torch.cat((self.cov_history, torch.unsqueeze(self.init_cov.detach().clone(), dim=2)), axis=2)
        if clean_history:
            self.state_history = self.init_state.detach().clone()
            self.cov_trace_history = torch.zeros((1,))
            self.cov_history = torch.unsqueeze(self.init_cov, dim=0)



    def filtering(self, observation,loc):
        with torch.no_grad():
            # print(self.GSSModel.r2)
            # observation: column vector
            x_last = self.state_post
            x_predict = self.GSSModel.f(x_last)

            y_predict = self.GSSModel.g(loc,x_predict)
            residual = angle_normalize(observation - y_predict)

            F_jacob = self.GSSModel.F
            H_jacob = self.GSSModel.Jacobian_g(loc,x_predict)
            cov_pred = (F_jacob @ self.cov_post @ torch.transpose(F_jacob, 0, 1)) + self.Q

            K_gain = cov_pred @ torch.transpose(H_jacob, 0, 1) @ \
                     torch.linalg.inv(H_jacob @ cov_pred @ torch.transpose(H_jacob, 0, 1) + self.R)

            x_post = x_predict + (K_gain @ residual)

            cov_post = (torch.eye(self.x_dim) - K_gain @ H_jacob) @ cov_pred
            cov_trace = torch.trace(cov_post)

            self.state_post = x_post.detach().clone()
            self.cov_post = cov_post.detach().clone()
            self.state_history = torch.cat((self.state_history, x_post.clone()), axis=1)
            self.cov_trace_history = torch.cat((self.cov_trace_history, cov_trace.reshape(-1).clone()))
            self.pk = cov_pred
            self.cov_history = torch.cat((self.cov_history, torch.unsqueeze(cov_post, dim=0)), axis=0)

class True_Kalman_Filter():
    def __init__(self, GSSModel: GSSModel):
        self.x_dim = GSSModel.x_dim
        self.y_dim = GSSModel.y_dim
        self.GSSModel = GSSModel

        self.init_state = GSSModel.init_state
        self.Q = GSSModel.cov_q
        self.R = GSSModel.cov_r

        self.init_state = GSSModel.init_state

        self.init_cov = GSSModel.init_cov
        self.state_history = self.init_state.detach().clone()
        self.reset(clean_history=True)

    def reset(self, clean_history=False):
        self.state_post = self.init_state.detach().clone()
        self.cov_post = self.init_cov.detach().clone()
        self.state_history = torch.cat((self.state_history, self.state_post), axis=1)
        self.cov_post = self.init_cov.detach().clone()
        if clean_history:
            self.state_history = self.init_state.detach().clone()
            self.cov_trace_history = torch.zeros((1,))
            self.cov_history = torch.unsqueeze(self.init_cov, dim=0)


    def filtering(self, z, loc):
        loc=loc.reshape(3, 1)
        x_predict = self.GSSModel.F @ self.state_post
        cov_predict = self.GSSModel.F @ self.cov_post @ self.GSSModel.F.T + self.Q

        sin_z1 = torch.sin(z[0])
        cos_z1 = torch.cos(z[0])
        sin_z2 = torch.sin(z[1])
        cos_z2 = torch.cos(z[1])


        u_zhuanzhi = torch.tensor([
            [ sin_z1, -cos_z1, 0.0],
            [-sin_z2 * cos_z1, -sin_z2 * sin_z1, cos_z2]
        ], dtype=torch.float32)

        M = torch.cat([torch.eye(3), torch.zeros(3, 3)], dim=1)
        z_pseudo = u_zhuanzhi @ loc
        H = u_zhuanzhi @ M

        dkk1 = M @ x_predict - loc

        z_predict = self.GSSModel.g(loc,x_predict)

        R1 = (torch.norm(dkk1, 2) ** 2) * self.GSSModel.cov_r[0,0] * (torch.cos(z_predict[1]) ** 2)
        R2 = (torch.norm(dkk1, 2) ** 2) * self.GSSModel.cov_r[1,1]
        R = torch.diag(torch.tensor([R1, R2], dtype=torch.float32))

        # ---------------- 卡尔曼增益 ----------------
        S = H @ cov_predict @ H.T + R
        K = cov_predict @ H.T @ torch.linalg.inv(S)

        # ---------------- 更新状态 ----------------
        x_post = x_predict + K @ (z_pseudo - H @ x_predict)
        cov_post = (torch.eye(self.x_dim) - K @ H) @ cov_predict

        # ---------------- 补偿项 Ck ----------------
        z_est = self.GSSModel.g(loc,x_post)

        a1 = torch.tensor([torch.cos(z_est[0]), torch.sin(z_est[0]), 0.0], dtype=torch.float32)
        a2 = torch.tensor([
            torch.cos(z_est[1]) * torch.cos(z_est[0]),
            torch.cos(z_est[1]) * torch.sin(z_est[0]),
            torch.sin(z_est[1])
        ], dtype=torch.float32)
        a3 = torch.tensor([
            torch.sin(z_est[1]) * torch.cos(z_est[1]) * torch.sin(z_est[1]) * torch.cos(z_est[0]),
            torch.sin(z_est[1]) * torch.cos(z_est[1]) * torch.sin(z_est[1]) * torch.sin(z_est[0]),
            torch.sin(z_est[1]) * torch.cos(z_est[1]) * (-torch.cos(z_est[1]))
        ], dtype=torch.float32)

        dkk1 = M @ x_post - loc
        R1 = (torch.norm(dkk1, 2) ** 2) * self.GSSModel.cov_r[0,0] * (torch.cos(z_est[1]) ** 2)
        R2 = (torch.norm(dkk1, 2) ** 2) * self.GSSModel.cov_r[1,1]

        C1 = -self.GSSModel.cov_r[0,0] * torch.norm(dkk1, 2) * M.T @ a1
        C2 = torch.norm(dkk1, 2) * M.T @ (-self.GSSModel.cov_r[1,1] * a2 + 0.5 * self.GSSModel.cov_r[0,0] * a3)
        Ck = cov_post @ (C1 / R1 + C2 / R2)
        Ck=Ck.reshape(6, 1)
        x_post = x_post - Ck

        # ---------------- z_BC 判断 ----------------
        z_BC = self.GSSModel.g(loc,x_post)
        if torch.abs(z_BC[0] - z[0]) < 3*self.GSSModel.r[0] and torch.abs(z_BC[1] - z[1]) < 3*self.GSSModel.r[1]:
            G = torch.tensor([
                [torch.sin(z_BC[0]), -torch.cos(z_BC[0]), 0.0],
                [-torch.sin(z_BC[1])*torch.cos(z_BC[0]),
                 -torch.sin(z_BC[1])*torch.sin(z_BC[0]),
                 torch.cos(z_BC[1])]
            ], dtype=torch.float32) @ M

            S_IV = G @ cov_predict @ G.T + R
            K_IV = cov_predict @ G.T @ torch.linalg.inv(S_IV)
            x_post = x_predict + K_IV @ (z_pseudo - H @ x_predict)
            cov_post = (torch.eye(self.x_dim) - K_IV @ H) @ cov_predict

        # ---------------- 保存 ----------------
        self.state_post = x_post.detach().clone()
        self.cov_post = cov_post.detach().clone()
        self.state_history = torch.cat((self.state_history, x_post.clone()), axis=1)
        self.cov_trace_history = torch.cat((self.cov_trace_history, torch.trace(cov_post).reshape(-1)))
        self.cov_history = torch.cat((self.cov_history, cov_post.unsqueeze(0)), dim=0)

        return x_post, cov_post

class KalmanNet_Filter():
    def __init__(self, GSSModel: GSSModel):

        self.x_dim = GSSModel.x_dim
        self.y_dim = GSSModel.y_dim
        self.GSSModel = GSSModel

        self.kf_net = DNN_KalmanNet_GSS(self.x_dim, self.y_dim)

        self.Q = GSSModel.cov_q
        self.R = GSSModel.cov_r
        self.init_state = GSSModel.init_state

        self.init_cov = GSSModel.init_cov
        self.cov_history = self.init_cov.detach().clone()

        self.tm = TransitionModel(self.x_dim, self.y_dim)
        self.reset(clean_history=True)

    def reset(self, clean_history=False):
        self.dnn_first = True
        self.tm.initialize_hidden()
        self.kf_net.initialize_hidden()
        self.state_post = self.init_state.detach().clone()
        self.cov_post = self.init_cov.detach().clone()
        if clean_history:
            self.state_history = self.init_state.detach().clone()
            self.cov_history = torch.unsqueeze(self.init_cov, dim=0)
        #self.cov_history = torch.cat((self.cov_history, torch.unsqueeze(self.cov_post, dim=0)), axis=0)
        #self.state_history = torch.cat((self.state_history, self.state_post), axis=1)




    def filtering(self, z,loc):
        # observation: column vector

        if self.dnn_first:
            self.state_post_past = self.state_post.detach().clone()
        x_predict = self.GSSModel.F @ self.state_post

        if self.dnn_first:
            self.state_pred_past = x_predict.detach().clone()
            self.obs_past = z.detach().clone()
        state_inno = self.state_post_past - self.state_pred_past
        diff_state = self.state_post - self.state_post_past


        loc = loc.reshape(3, 1)
        sin_z1 = torch.sin(z[0])
        cos_z1 = torch.cos(z[0])
        sin_z2 = torch.sin(z[1])
        cos_z2 = torch.cos(z[1])
        u_zhuanzhi = torch.tensor([
            [sin_z1, -cos_z1, 0.0],
            [-sin_z2 * cos_z1, -sin_z2 * sin_z1, cos_z2]
        ], dtype=torch.float32)
        M = torch.cat([torch.eye(3), torch.zeros(3, 3)], dim=1)
        z_pseudo = u_zhuanzhi @ loc
        H = u_zhuanzhi @ M
        # u_input = u_zhuanzhi.reshape((-1, 1))
        a, b = self.tm(state_inno, diff_state,z.reshape((-1, 1)),loc)
        x_predict += a
        cov_predict = self.GSSModel.F @ self.cov_post @ self.GSSModel.F.T+self.Q+b

        dkk1 = M @ x_predict - loc

        z_predict = self.GSSModel.g(loc, x_predict)

        R1 = (torch.norm(dkk1, 2) ** 2) * self.GSSModel.cov_r[0, 0] * (torch.cos(z_predict[1]) ** 2)
        R2 = (torch.norm(dkk1, 2) ** 2) * self.GSSModel.cov_r[1, 1]
        R = torch.diag(torch.tensor([R1, R2], dtype=torch.float32))

        # ---------------- 卡尔曼增益 ----------------
        S = H @ cov_predict @ H.T + R
        K = cov_predict @ H.T @ torch.linalg.inv(S)

        # ---------------- 更新状态 ----------------
        x_post = x_predict + K @ (z_pseudo - H @ x_predict)
        cov_post = (torch.eye(self.x_dim) - K @ H) @ cov_predict

        # ---------------- 补偿项 Ck ----------------
        z_est = self.GSSModel.g(loc, x_post)

        a1 = torch.tensor([torch.cos(z_est[0]), torch.sin(z_est[0]), 0.0], dtype=torch.float32)
        a2 = torch.tensor([
            torch.cos(z_est[1]) * torch.cos(z_est[0]),
            torch.cos(z_est[1]) * torch.sin(z_est[0]),
            torch.sin(z_est[1])
        ], dtype=torch.float32)
        a3 = torch.tensor([
            torch.sin(z_est[1]) * torch.cos(z_est[1]) * torch.sin(z_est[1]) * torch.cos(z_est[0]),
            torch.sin(z_est[1]) * torch.cos(z_est[1]) * torch.sin(z_est[1]) * torch.sin(z_est[0]),
            torch.sin(z_est[1]) * torch.cos(z_est[1]) * (-torch.cos(z_est[1]))
        ], dtype=torch.float32)

        dkk1 = M @ x_post - loc
        R1 = (torch.norm(dkk1, 2) ** 2) * self.GSSModel.cov_r[0, 0] * (torch.cos(z_est[1]) ** 2)
        R2 = (torch.norm(dkk1, 2) ** 2) * self.GSSModel.cov_r[1, 1]

        C1 = -self.GSSModel.cov_r[0, 0] * torch.norm(dkk1, 2) * M.T @ a1
        C2 = torch.norm(dkk1, 2) * M.T @ (-self.GSSModel.cov_r[1, 1] * a2 + 0.5 * self.GSSModel.cov_r[0, 0] * a3)
        Ck = cov_post @ (C1 / R1 + C2 / R2)
        Ck = Ck.reshape(6, 1)
        x_post = x_post - Ck
        wk=x_predict- self.state_pred_past
        p=torch.diag(cov_post@torch.linalg.inv(cov_predict)).reshape((-1,1))
        c, d = self.kf_net(wk, p,torch.diag(self.Q).reshape((-1,1)))
        x_post=x_post-c
        cov_post=cov_post+d
        self.dnn_first = False
        self.state_pred_past = x_predict.detach().clone()
        self.state_post_past = self.state_post.detach().clone()
        self.obs_past = z.detach().clone()

        self.state_post = x_post.detach().clone()
        self.state_history = torch.cat((self.state_history, x_post.clone()), axis=1)
        self.cov_post = cov_post.detach().clone()
        self.cov_history = torch.cat((self.cov_history, torch.unsqueeze(cov_post, dim=0)), axis=0)


class KalmanNet_Filter_v2():
    def __init__(self, GSSModel: GSSModel):

        self.x_dim = GSSModel.x_dim
        self.y_dim = GSSModel.y_dim
        self.GSSModel = GSSModel

        self.kf_net = KNet_architecture_v2(self.x_dim, self.y_dim)
        self.init_state = GSSModel.init_state
        self.init_cov = GSSModel.init_cov
        self.cov_history = self.init_cov.detach().clone()

        self.reset(clean_history=True)

    def reset(self, clean_history=False):
        self.dnn_first = True
        self.kf_net.initialize_hidden()
        self.state_post = self.init_state.detach().clone()
        self.cov_post = self.init_cov.detach().clone()
        if clean_history:
            self.state_history = self.init_state.detach().clone()
            self.cov_trace_history = torch.zeros((1,))
            self.cov_history = torch.unsqueeze(self.init_cov, dim=0)
        self.state_history = torch.cat((self.state_history, self.state_post), axis=1)

    def filtering(self, observation, loc):
        # observation: column vector
        loc = loc.reshape(3, 1)
        if self.dnn_first:
            self.state_post_past = self.state_post.detach().clone()

        x_last = self.state_post
        x_predict = self.GSSModel.f(x_last)

        if self.dnn_first:
            self.state_pred_past = x_predict.detach().clone()
            self.obs_past = observation.detach().clone()

        y_predict = self.GSSModel.g(loc,x_predict)
        residual = angle_normalize(observation - y_predict)

        ## input 1: x_{k-1 | k-1} - x_{k-1 | k-2}
        state_inno = self.state_post_past - self.state_pred_past
        ## input 2: residual
        ## input 3: x_k - x_{k-1}
        diff_state = self.state_post - self.state_post_past
        ## input 4: y_k - y_{k-1}
        diff_obs = angle_normalize(observation - self.obs_past)

        K_gain = self.kf_net(diff_obs, residual, diff_state, state_inno)

        # state_inno_in = F.normalize(state_inno, p=2, dim=0, eps=1e-12)
        # residual_in = F.normalize(residual, p=2, dim=0, eps=1e-12)
        # diff_state_in = F.normalize(diff_state, p=2, dim=0, eps=1e-12)
        # diff_obs_in = F.normalize(diff_obs, p=2, dim=0, eps=1e-12)
        # # residual_in = residual
        # # diff_obs_in = diff_obs
        # K_gain = self.kf_net(state_inno_in, residual_in, diff_state_in, diff_obs_in)

        x_post = x_predict + (K_gain @ residual)
        cov_post = self.init_cov.detach().clone()
        self.dnn_first = False
        self.state_pred_past = x_predict.detach().clone()
        self.state_post_past = self.state_post.detach().clone()
        self.obs_past = observation.detach().clone()
        self.state_post = x_post.detach().clone()
        self.state_history = torch.cat((self.state_history, x_post.clone()), axis=1)
        self.cov_history = torch.cat((self.cov_history, torch.unsqueeze(cov_post, dim=0)), axis=0)


class Split_KalmanNet_Filter():
    def __init__(self, GSSModel: GSSModel):

        self.x_dim = GSSModel.x_dim
        self.y_dim = GSSModel.y_dim
        self.GSSModel = GSSModel

        self.kf_net = DNN_SKalmanNet_GSS(self.x_dim, self.y_dim)
        self.init_state = GSSModel.init_state
        self.init_cov = GSSModel.init_cov
        self.cov_history = self.init_cov.detach().clone()

        self.reset(clean_history=True)

    def reset(self, clean_history=False):
        self.dnn_first = True
        self.kf_net.initialize_hidden()
        self.state_post = self.init_state.detach().clone()
        self.cov_post = self.init_cov.detach().clone()
        if clean_history:
            self.state_history = self.init_state.detach().clone()

            self.cov_history = torch.unsqueeze(self.init_cov, dim=0)
        self.state_history = torch.cat((self.state_history, self.state_post), axis=1)

    def filtering(self, observation, loc):
        # observation: column vector
        loc = loc.reshape(3, 1)
        if self.dnn_first:
            self.state_post_past = self.state_post.detach().clone()

        x_last = self.state_post
        x_predict = self.GSSModel.f(x_last)

        if self.dnn_first:
            self.state_pred_past = x_predict.detach().clone()
            self.obs_past = observation.detach().clone()

        y_predict = self.GSSModel.g(loc,x_predict)
        residual = angle_normalize(observation - y_predict)

        ## input 1: x_{k-1 | k-1} - x_{k-1 | k-2}
        state_inno = self.state_post_past - self.state_pred_past
        ## input 2: residual
        ## input 3: x_k - x_{k-1}
        diff_state = self.state_post - self.state_post_past
        ## input 4: y_k - y_{k-1}
        diff_obs = angle_normalize(observation - self.obs_past)
        ## input 6: Jacobian
        H_jacob = self.GSSModel.Jacobian_g(loc,x_predict)
        ## input 5: linearization error
        # linearization_error = H_jacob@x_predict
        linearization_error = angle_normalize(y_predict - H_jacob @ x_predict)

        H_jacob_in = H_jacob.reshape((-1, 1))
        # H_jacob_in = F.normalize(H_jacob_in, p=2, dim=0, eps=1e-12)
        linearization_error_in = linearization_error
        # linearization_error_in = F.normalize(linearization_error, p=2, dim=0, eps=1e-12)
        (Pk, Sk) = self.kf_net(state_inno, residual, diff_state, diff_obs, linearization_error_in, H_jacob_in)

        # state_inno_in = F.normalize(state_inno, p=2, dim=0, eps=1e-12)
        # residual_in = F.normalize(residual, p=2, dim=0, eps=1e-12)
        # diff_state_in = F.normalize(diff_state, p=2, dim=0, eps=1e-12)
        # diff_obs_in = F.normalize(diff_obs, p=2, dim=0, eps=1e-12)
        # # residual_in = residual
        # # diff_obs_in = diff_obs
        # (Pk, Sk) = self.kf_net(state_inno_in, residual_in, diff_state_in, diff_obs_in, linearization_error, H_jacob.reshape((-1,1)))

        K_gain = Pk @ torch.transpose(H_jacob, 0, 1) @ Sk

        x_post = x_predict + (K_gain @ residual)
        cov_post = (torch.eye(self.x_dim) - K_gain @ H_jacob) @ Pk
        self.dnn_first = False
        self.state_pred_past = x_predict.detach().clone()
        self.state_post_past = self.state_post.detach().clone()
        self.obs_past = observation.detach().clone()
        self.state_post = x_post.detach().clone()
        self.state_history = torch.cat((self.state_history, x_post.clone()), axis=1)
        self.cov_history = torch.cat((self.cov_history, torch.unsqueeze(cov_post, dim=0)), axis=0)


class Cholesky_KalmanNet_Filter():
    def __init__(self, GSSModel: GSSModel):

        self.x_dim = GSSModel.x_dim
        self.y_dim = GSSModel.y_dim
        self.GSSModel = GSSModel

        self.kf_net = DNN_CKN(self.x_dim, self.y_dim)

        self.init_state = GSSModel.init_state
        self.init_cov = GSSModel.init_cov

        self.Q = GSSModel.cov_q
        self.R = GSSModel.cov_r

        # self.init_cov = torch.zeros((self.x_dim, self.x_dim))
        self.state_history = self.init_state.detach().clone()

        self.cov_history = self.init_cov.detach().clone()

        self.Pk_history = torch.eye(self.x_dim)
        self.Sk_history = torch.eye(self.y_dim)

        self.reset(clean_history=True)

    def reset(self, clean_history=False):
        self.dnn_first = True
        self.kf_net.initialize_hidden()
        self.state_post = self.init_state.detach().clone()
        self.cov_post = self.init_cov.detach().clone()
        if clean_history:
            # Clean history for a new Trajectory, with inital states
            self.state_history = self.init_state.detach().clone()

            self.cov_history = torch.unsqueeze(self.init_cov, dim=0)
            self.Pk_history = torch.unsqueeze(torch.eye(self.x_dim), dim=0)
            self.Sk_history = torch.unsqueeze(torch.eye(self.y_dim), dim=0)
        # self.state_history = torch.cat((self.state_history, self.state_post), axis=1)

    def filtering(self, observation, loc):
        # observation: column vector
        loc = loc.reshape(3, 1)
        if self.dnn_first:
            self.state_post_past = self.state_post.detach().clone()

        x_last = self.state_post  # 上一时刻后验
        x_predict = self.GSSModel.f(x_last)  # 预测值

        if self.dnn_first:
            self.state_pred_past = x_predict.detach().clone()
            self.obs_past = observation.detach().clone()

        y_predict = self.GSSModel.g(loc,x_predict)
        residual = angle_normalize(observation - y_predict)

        ## input 1: x_{k-1 | k-1} - x_{k-1 | k-2}
        state_inno = self.state_post_past - self.state_pred_past
        ## input 2: residual
        ## input 3: x_k - x_{k-1}
        diff_state = self.state_post - self.state_post_past
        ## input 4: y_k - y_{k-1}
        diff_obs = angle_normalize(observation - self.obs_past)
        ## input 6: Jacobian
        H_jacob = self.GSSModel.Jacobian_g(loc,x_predict)
        ## input 5: linearization error
        # linearization_error = H_jacob@x_predict
        linearization_error = angle_normalize(y_predict - H_jacob @ x_predict)

        H_jacob_in = H_jacob.reshape((-1, 1))
        # H_jacob_in = F.normalize(H_jacob_in, p=2, dim=0, eps=1e-12)
        linearization_error_in = linearization_error
        # linearization_error_in = F.normalize(linearization_error, p=2, dim=0, eps=1e-12)
        (Pk, Sk) = self.kf_net(state_inno, residual, diff_state, diff_obs, linearization_error_in, H_jacob_in)

        # state_inno_in = F.normalize(state_inno, p=2, dim=0, eps=1e-12)
        # residual_in = F.normalize(residual, p=2, dim=0, eps=1e-12)
        # diff_state_in = F.normalize(diff_state, p=2, dim=0, eps=1e-12)
        # diff_obs_in = F.normalize(diff_obs, p=2, dim=0, eps=1e-12)
        # # residual_in = residual
        # # diff_obs_in = diff_obs
        # (Pk, Sk) = self.kf_net(state_inno_in, residual_in, diff_state_in, diff_obs_in, linearization_error, H_jacob.reshape((-1,1)))
        # Pk = Pk + self.Q + 1e-6 * torch.eye(Pk.size(0))
        # Sk = Sk + self.R + 1e-6 * torch.eye(Sk.size(0))

        # K_gain = Pk @ torch.transpose(H_jacob, 0, 1) @ Sk
        # print(Sk)
        try:
            # K_gain = Pk @ torch.transpose(H_jacob, 0, 1) @ torch.inverse(Sk)
            K_gain = Pk @ torch.transpose(H_jacob, 0, 1) @ torch.inverse(Sk)
        except:
            Sk = Sk + 1e-6 * torch.eye(Sk.size(0))
            K_gain = Pk @ torch.transpose(H_jacob, 0, 1) @ torch.inverse(Sk)

        x_post = x_predict + (K_gain @ residual)

        self.dnn_first = False
        self.state_pred_past = x_predict.detach().clone()
        self.state_post_past = self.state_post.detach().clone()  # 上上时刻
        self.obs_past = observation.detach().clone()
        self.state_post = x_post.detach().clone()  # 上时刻
        self.state_history = torch.cat((self.state_history, x_post.clone()), axis=1)

        # cov_post = (torch.eye(self.x_dim) - K_gain @ H_jacob) @ Pk
        cov_post = (torch.eye(self.x_dim) - K_gain @ H_jacob) @ Pk * (
                torch.eye(self.x_dim) - K_gain @ H_jacob).T + K_gain @ self.R @ K_gain.T
        cov_post = 0.5 * (cov_post + cov_post.T)

        self.cov_post = cov_post.detach().clone()
        self.cov_history = torch.cat((self.cov_history, torch.unsqueeze(cov_post, dim=0)), axis=0)
        self.Pk_history = torch.cat([self.Pk_history, torch.unsqueeze(Pk, dim=0)], 0)
        self.Sk_history = torch.cat([self.Sk_history, torch.unsqueeze(Sk, dim=0)], 0)

