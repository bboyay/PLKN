from typing import Union
import torch
from GSSFiltering.filtering import KalmanNet_Filter, Split_KalmanNet_Filter, KalmanNet_Filter_v2, Cholesky_KalmanNet_Filter
from GSSFiltering.tester import Tester
import os
import configparser

config = configparser.ConfigParser()
config.read('./config.ini')



if not os.path.exists('./.model_saved'):
    os.mkdir('./.model_saved')

print_num = 25
save_num = int(config['Train']['valid_period'])

lr_split = float(config['Train.Split']['learning_rate'])
lr_kalman = float(config['Train.Kalman']['learning_rate'])
lr_split_sym = float(config['Train.Split.Sym']['learning_rate'])
wd_split = float(config['Train.Split']['weight_decay'])
wd_kalman = float(config['Train.Kalman']['weight_decay'])
wd_split_sym =float(config['Train.Split.Sym']['weight_decay'])
def mse(target, predicted):
    """Mean Squared Error"""
    return torch.mean((target - predicted)**2)
    # return torch.sum(torch.square(target - predicted))

def Le(target, predicted):
    return torch.mean((target - predicted)**2)

def L1(target, predicted_mean, predicted_var_diag):
    return torch.mean(((target - predicted_mean)**2 - predicted_var_diag)**2)

def L2(predicted_var):
    eig_vals = torch.linalg.eigvals(predicted_var).real
    penalty = torch.sum(torch.clamp(-eig_vals, min=0))
    return penalty

def mse_psd(target, predicted_mean, predicted_var, LD=0):
    """Mean Squared Error + Positive Semi definite constraints"""
    L1 = mse(target, predicted_mean)
    eig_vals = torch.linalg.eigvals(predicted_var).real
    penalty = torch.sum(torch.clamp(-eig_vals, min=0))
    # eig_vals_clamped = torch.transpose(eig_vals_clamped, 1, 2)
    L2 = LD * penalty
    return L1 + L2, L1, L2
    # return torch.sum(torch.square(target - predicted))

def empirical_averaging(target, predicted_mean, predicted_var, beta=0.05):
    L1 = mse(target, predicted_mean)
    # L2 = torch.sum(torch.abs((target - predicted_mean)**2 - predicted_var))
    L2 = torch.mean(torch.abs((target - predicted_mean)**2 - predicted_var))

    return (1-beta)*L1 + beta * L2, L1, L2

def empirical_averaging_all(target, predicted_mean, predicted_cov, beta=0.05):
    L1 = mse(target, predicted_mean)
    # L2 = torch.sum(torch.abs((target - predicted_mean)**2 - predicted_var))
    err = target - predicted_mean
    # print(err[0, :, 0:1].shape)
    # print(predicted_cov[0,0,:].shape)
    n_batch = predicted_cov.shape[0]
    n_time = predicted_cov.shape[1]
    E_cov = 0
    for i in range(n_time):
        for j in range(n_batch):
            E_cov += torch.sum(torch.abs(err[j, :, i:i+1]@err[j, :, i:i+1].T- predicted_cov[j, i, :]))

    L2 = E_cov/(n_batch * n_time)

    # L2 = torch.mean(torch.cov((target - predicted_mean)) - predicted_cov)
    # L2 = torch.mean(torch.abs((target - predicted_mean)**2 - predicted_var))

    return (1-beta)*L1 + beta * L2, L1, L2



def EA_psd(target, predicted_mean, predicted_var, beta=0.2, LD=0.2):
    """Mean Squared Error + Positive Semi definite constraints"""
    L1 = empirical_averaging(target, predicted_mean, predicted_var, beta)
    eig_vals = torch.linalg.eigvals(predicted_var).real
    penalty = torch.sum(torch.clamp(-eig_vals, min=0))
    # eig_vals_clamped = torch.transpose(eig_vals_clamped, 1, 2)
    L2 = LD * penalty
    return L1 + L2, L1, L2

def gaussian_nll(target, predicted_mean, predicted_var):
    """Gaussian Negative Log Likelihood (assuming diagonal covariance)"""
    # predicted_var += 1e-12
    mahal = torch.square(target - predicted_mean) / torch.abs(predicted_var)
    element_wise_nll = 0.5 * (torch.log(torch.abs(predicted_var)) + torch.log(torch.tensor(2 * torch.pi)) + mahal)
    sample_wise_error = torch.sum(element_wise_nll, dim=-2)
    return torch.mean(sample_wise_error)
class Trainer():

    def __init__(self, 
                    dnn:Union[KalmanNet_Filter, Split_KalmanNet_Filter, KalmanNet_Filter_v2], 
                    data_path, save_path, mode=0):
        # Example:
        #   data_path = './.data/syntheticNL/train/(true)
        #   save_path = '(syntheticNL) Split_KalmanNet.pt'

        self.save_num = save_num

        self.dnn = dnn
        self.x_dim = self.dnn.x_dim
        self.y_dim = self.dnn.y_dim
        self.data_path = data_path
        self.save_path = save_path
        self.mode = mode

        self.loss_best = 10e10

        # self.data_x = torch.load('./.data/syntheticNL/train/(true)state.pt')
        self.data_x = torch.load(data_path + 'state.pt')
        self.data_y = torch.load(data_path + 'obs.pt')
        self.data_sensor_pos = torch.load(data_path + 'sensor_pos.pt')
        self.data_num = self.data_x.shape[0]
        self.seq_len = self.data_x.shape[2]
        assert(self.x_dim == self.data_x.shape[1])
        assert(self.y_dim == self.data_y.shape[1])
        assert(self.seq_len == self.data_y.shape[2])
        assert(self.data_num == self.data_y.shape[0])

        if self.mode == 0:
            if isinstance(self.dnn, KalmanNet_Filter):
                self.loss_fn = torch.nn.MSELoss()
                # self.loss_fn = torch.nn.SmoothL1Loss()
            elif isinstance(self.dnn, KalmanNet_Filter_v2): 
                self.loss_fn = torch.nn.MSELoss()
                # self.loss_fn = torch.nn.SmoothL1Loss()
        if self.mode == 1:
            self.loss_fn = torch.nn.SmoothL1Loss()
            # self.loss_fn = torch.nn.MSELoss()

        if self.mode == 0:
            # 1. 初始化参数列表，先加入所有网络都有的 `kf_net` 参数
            all_trainable_params = []
            if self.mode == 0:
                # 1. 初始化参数列表，先加入所有网络都有的 `kf_net` 参数
                if isinstance(self.dnn, KalmanNet_Filter_v2):
                    all_trainable_params = list(self.dnn.kf_net.parameters())

                # 2. 动态判断：如果当前网络有 `tm` 模块，就加入其参数（兼容 KalmanNet_Filter）
                # hasattr(obj, attr)：判断 obj 是否有 attr 属性，避免报错
                if hasattr(self.dnn, 'tm') and isinstance(self.dnn.tm, torch.nn.Module):
                    all_trainable_params += list(self.dnn.tm.parameters())
                    all_trainable_params += list(self.dnn.kf_net.parameters())

            # 3. 初始化优化器（共用同一套，参数列表已动态适配网络类型）
            self.optimizer = torch.optim.Adam(
                params=all_trainable_params,
                lr=lr_kalman,
                weight_decay=wd_kalman
            )

        if self.mode == 1:
            self.network1 = [self.dnn.kf_net.l1, self.dnn.kf_net.GRU1, self.dnn.kf_net.l2]
            self.network2 = [self.dnn.kf_net.l3, self.dnn.kf_net.GRU2, self.dnn.kf_net.l4]            
            param_group_1 = []
            for elem in self.network1:
                param_group_1 += [{'params': elem.parameters()}]
            param_group_2 = []
            for elem in self.network2:
                param_group_2 += [{'params': elem.parameters()}]
            if (isinstance(self.dnn, Split_KalmanNet_Filter)):
                self.optimizer_list = [torch.optim.Adam(param_group_1, lr=lr_split, weight_decay=wd_split),
                                       torch.optim.Adam(param_group_2, lr=lr_split, weight_decay=wd_split)]
            elif (isinstance(self.dnn, Cholesky_KalmanNet_Filter)):
                self.optimizer_list = [torch.optim.Adam(param_group_1, lr=lr_split_sym, weight_decay=wd_split_sym),
                                       torch.optim.Adam(param_group_2, lr=lr_split_sym, weight_decay=wd_split_sym)]
            self.unfreeze_net_current = 1

        cal_num_param = lambda model: sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(cal_num_param(self.dnn.kf_net))

        self.batch_size = int(config['Train']['batch_size'])
        self.alter_num = int(config['Train.Split']['alter_period'])

        self.train_count = 0
        self.data_idx = 0

    def train_batch(self):
        if self.mode == 0:
            self.train_batch_joint()
        elif self.mode == 1:
            if (isinstance(self.dnn, Split_KalmanNet_Filter)) or isinstance(self.dnn, Cholesky_KalmanNet_Filter) :
                self.train_batch_alternative()
            else:
                    raise NotImplementedError()
        else:
            raise NotImplementedError()

    def train_batch_alternative(self):

        if self.train_count > 0 and self.train_count % self.alter_num == 0:
            if self.unfreeze_net_current == 1:                        
                self.unfreeze_net_current = 2
            elif self.unfreeze_net_current == 2:           
                self.unfreeze_net_current = 1

        self.optimizer = self.optimizer_list[self.unfreeze_net_current-1]

        self.optimizer.zero_grad()


        if self.data_idx + self.batch_size >= self.data_num:
            self.data_idx = 0
            shuffle_idx = torch.randperm(self.data_x.shape[0])
            self.data_x = self.data_x[shuffle_idx]
            self.data_y = self.data_y[shuffle_idx]
            self.data_sensor_pos = self.data_sensor_pos[shuffle_idx]
        batch_x = self.data_x[self.data_idx : self.data_idx+self.batch_size]
        batch_y = self.data_y[self.data_idx : self.data_idx+self.batch_size]
        batch_sensor_pos = self.data_sensor_pos[self.data_idx: self.data_idx + self.batch_size]
        x_hat = torch.zeros_like(batch_x)
        cov_hat = torch.zeros(self.batch_size, self.seq_len, self.x_dim, self.x_dim)
        cov_hat_diag = torch.zeros(self.batch_size, self.x_dim, self.seq_len,)
        if isinstance(self.dnn, Cholesky_KalmanNet_Filter) :
            Pk_hat = torch.zeros(self.batch_size, self.seq_len, self.x_dim, self.x_dim)
            Sk_hat = torch.zeros(self.batch_size, self.seq_len, self.y_dim, self.y_dim)


        for i in range(self.batch_size):
            self.dnn.state_post = batch_x[i,:,0].reshape((-1,1))+torch.linalg.cholesky(self.dnn.init_cov) @ torch.randn(self.x_dim, 1)
            for ii in range(1, self.seq_len):
                self.dnn.filtering(batch_y[i,:,ii].reshape((-1,1)),batch_sensor_pos[i,:,ii])
            x_hat[i] = self.dnn.state_history[:, -self.seq_len:]


            if isinstance(self.dnn, Cholesky_KalmanNet_Filter):
                cov_hat[i] = self.dnn.cov_history[-self.seq_len:, :, :]
                cov_hat_diag[i] = (torch.diagonal(cov_hat[i], dim1=-2, dim2=-1)).T
                Pk_hat[i] = self.dnn.Pk_history[-self.seq_len:, :, :]
                Sk_hat[i] = self.dnn.Sk_history[-self.seq_len:, :, :]

            self.dnn.reset(clean_history=False)
        # loss = self.loss_fn(batch_x[:,[0,3],1:], x_hat[:,[0,3],1:])

        if isinstance(self.dnn, Split_KalmanNet_Filter) :
            loss = self.loss_fn(batch_x[:,:,1:], x_hat[:,:,1:])
            # loss, _, _ = empirical_averaging_all(batch_x[:, :, 1:], x_hat[:, :, 1:], cov_hat[:, 1:, :, :], beta=0.05)
        elif isinstance(self.dnn, Cholesky_KalmanNet_Filter) :
            loss, _, _ = empirical_averaging_all(batch_x[:, :, 1:], x_hat[:, :, 1:], cov_hat[:, 1:, :, :], beta=0.02)
        loss.backward()
        self.train_loss =loss
        ## gradient clipping with maximum value 10
        torch.nn.utils.clip_grad_norm_(self.dnn.kf_net.parameters(), 10)

        self.optimizer.step()
        # self.scheduler_list[self.unfreeze_net_current-1].step()

        self.train_count += 1
        self.data_idx += self.batch_size

        if self.train_count % save_num == 0:
            try:
                torch.save(self.dnn.kf_net, './.model_saved/' + self.save_path[:-3] + '_' + str(self.train_count) + '.pt')
            except:
                print('here')
                pass
        if self.train_count % print_num == 1:
            print(f'[Model {self.save_path}] [Train {self.train_count}] loss = {loss:.4f}')

        self.train_loss = loss
        self.train_x_hat = x_hat
        self.train_cov_hat = cov_hat
        self.train_cov_hat_diag = cov_hat_diag


    def train_batch_joint(self):
        if hasattr(self.dnn, 'kf_net'):
            self.dnn.kf_net.train()  # kf_net进入训练模式
        if hasattr(self.dnn, 'tm') and self.dnn.tm is not None:
            self.dnn.tm.train()  # 若tm包含dropout等，也需进入训练模式
        self.optimizer.zero_grad()

        if self.data_idx + self.batch_size >= self.data_num:
            self.data_idx = 0
            shuffle_idx = torch.randperm(self.data_x.shape[0])
            self.data_x = self.data_x[shuffle_idx]
            self.data_y = self.data_y[shuffle_idx]
            self.data_sensor_pos = self.data_sensor_pos[shuffle_idx]
        batch_x = self.data_x[self.data_idx : self.data_idx+self.batch_size]
        batch_y = self.data_y[self.data_idx : self.data_idx+self.batch_size]
        batch_sensor_pos = self.data_sensor_pos[self.data_idx: self.data_idx + self.batch_size]
        x_hat = torch.zeros_like(batch_x)            

        for i in range(self.batch_size):
            self.dnn.state_post = batch_x[i,:,0].reshape((-1,1)) +torch.linalg.cholesky(self.dnn.init_cov) @ torch.randn(self.x_dim, 1)
            for ii in range(1, self.seq_len):
                self.dnn.filtering(batch_y[i,:,ii].reshape((-1,1)),batch_sensor_pos[i,:,ii])
            x_hat[i] = self.dnn.state_history[:,-self.seq_len:]                
            self.dnn.reset(clean_history=False)
        cov_hat = torch.zeros(self.batch_size, self.seq_len, self.x_dim, self.x_dim)
        if isinstance(self.dnn,  KalmanNet_Filter):
            cov_hat[i] = self.dnn.cov_history[-self.seq_len:, :, :]
        if isinstance(self.dnn, KalmanNet_Filter) :
            loss, _, _ = empirical_averaging_all(batch_x[:, :, 1:], x_hat[:, :, 1:], cov_hat[:, 1:, :, :], beta=0.05)
            #loss = self.loss_fn(batch_x[:, :, 1:], x_hat[:, :, 1:])
        elif isinstance(self.dnn, KalmanNet_Filter_v2) :
            loss = self.loss_fn(batch_x[:,:,1:], x_hat[:,:,1:])
        #loss = self.loss_fn(batch_x[:,:,1:], x_hat[:,:,1:])
        loss.backward()
        # if hasattr(self.dnn, 'tm') and self.dnn.tm is not None:
        #     for name, param in self.dnn.tm.named_parameters():
        #         if param.grad is not None:
        #             print(f"tm参数 {name} 的梯度范数: {param.grad.norm().item()}")
        #         else:
        #             print(f"tm参数 {name} 无梯度（可能未参与计算）")
        # else:
        #     print("未找到 tm 模块或 tm 模块为 None")
        self.train_loss = loss
        ## gradient clipping with maximum value 10
        if hasattr(self.dnn, 'kf_net'):
            torch.nn.utils.clip_grad_norm_(self.dnn.kf_net.parameters(), 10)

        if hasattr(self.dnn, 'tm'):
            torch.nn.utils.clip_grad_norm_(self.dnn.tm.parameters(), 10)
        self.optimizer.step()

        self.train_count += 1
        self.data_idx += self.batch_size

        if self.train_count % save_num == 0:
            try:
                if isinstance(self.dnn, KalmanNet_Filter):
                    torch.save({
                        "model_state": self.dnn.kf_net.state_dict(),
                        "model_pre_state": self.dnn.tm.state_dict()
                    }, './.model_saved/' + self.save_path[:-3] + '_' + str(self.train_count) + '.pt')
                else:
                    torch.save(self.dnn.kf_net,
                               './.model_saved/' + self.save_path[:-3] + '_' + str(self.train_count) + '.pt')
            except:
                print('here')
                pass
        if self.train_count % print_num == 1:
            print(f'[Model {self.save_path}] [Train {self.train_count}] loss = {loss:.4f}')


    def validate(self, tester):
        if tester.loss.item() < self.loss_best:
            try:
                if isinstance(self.dnn, KalmanNet_Filter):
                    torch.save({
                        "model_state": tester.filter.kf_net.state_dict(),
                        "model_pre_state": tester.filter.tm.state_dict()
                    }, './.model_saved/' + self.save_path[:-3] + '_' + 'best.pt')
                else:
                    torch.save(tester.filter.kf_net, './.model_saved/' + self.save_path[:-3] + '_best.pt')
                print(f'Save best model at {self.save_path} & train {self.train_count} & loss = {tester.loss:.4f}')
                self.loss_best = tester.loss.item()
            except:
                pass
        self.valid_loss = tester.loss.item()
