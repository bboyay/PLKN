import torch
import os
import numpy as np
import math, random
import configparser

config = configparser.ConfigParser()
config.read('./config.ini')

if not os.path.exists('./.data'):
    os.mkdir('./.data')


class GSSModel():
    def __init__(self):
        self.cov_q = None
        self.cov_r = None
        self.x_dim = None
        self.y_dim = None

    def generate_data(self):
        raise NotImplementedError()

    def f(self, current_state):
        raise NotImplementedError()
    def g(self, current_state):
        raise NotImplementedError()
    def Jacobian_f(self, x):
        raise NotImplementedError()
    def Jacobian_g(self, x):
        raise NotImplementedError()

    def next_state(self, current_state, current_model):
        noise = np.random.multivariate_normal(np.zeros(self.x_dim), self.cov_q)
        return torch.matmul(current_model, current_state) + torch.tensor(noise, dtype=torch.float).reshape((-1,1))
    def observe(self, sensor_pos,current_state):
        noise = np.random.multivariate_normal(np.zeros(self.y_dim), self.cov_r)
        return self.g(sensor_pos,current_state) + torch.tensor(noise, dtype=torch.float).reshape((-1, 1))
class SyntheticNLModel(GSSModel):
    def __init__(self, mode='train'):
        super().__init__()
        self.config = config['SyntheticNL']
        self.is_linear = bool(int(self.config['is_linear']))
        # mode = 'train' or 'valid' or 'test'
        self.mode = mode
        if self.mode not in ['train', 'valid', 'test']:
            raise ValueError('Possible mode = ["train", "valid", "test"]')

        self.x_dim = 6
        self.y_dim = 2
        T = 1

        # self.qx = 10.0
        # self.qv = 10.0
        self.q = 6
        #
        # Q0 = torch.diag(torch.tensor([self.qx, self.qy, self.qz], dtype=torch.float32))
        #
        # Q_top = torch.cat([(T ** 3 / 3) * Q0, (T ** 2 / 2) * Q0], dim=1)
        # Q_bottom = torch.cat([(T ** 2 / 2) * Q0, T * Q0], dim=1)
        # self.cov_q = torch.cat([Q_top, Q_bottom], dim=0)  # shape 6×6
        self.cov_q = torch.tensor([self.q**2], dtype=torch.float32) * torch.eye(self.x_dim)

        self.r2 = torch.tensor(1 * math.pi / 180, dtype=torch.float32)
        self.r =torch.tensor([1 * math.pi / 180,1 * math.pi / 180], dtype=torch.float32)


        self.cov_r = (self.r2 ** 2) * torch.eye(self.y_dim,dtype=torch.float32)

        self.transition_model_hidden_dim = int(self.config['transition_model_hidden_dim'])
        self.batch_size = int(self.config['batch_size'])

        self.F = torch.cat([
            torch.cat([torch.eye(3), T * torch.eye(3)], dim=1),
            torch.cat([torch.zeros(3, 3), torch.eye(3)], dim=1)
        ], dim=0)

        omega1=5 * math.pi / 180
        self.models_CT1 = torch.tensor([
            [1, 0, 0,math.sin(omega1 * T) / omega1, -(1 - math.cos(omega1 * T)) / omega1,0],
            [0, 1, 0,(1 - math.cos(omega1 * T)) / omega1, math.sin(omega1 * T) / omega1,0],
            [0, 0, 1, 0, 0, 1],
            [0, 0,0, math.cos(omega1 * T), -math.sin(omega1 * T),0],
            [0, 0,0, math.sin(omega1 * T), math.cos(omega1 * T),0],
            [0, 0, 0, 0,0,1]
        ], dtype=torch.float32)
        # self.F=self.models_CT1
        # 初始状态与协方差
        self.init_state = torch.tensor([0, 0, 0, 0,0,0]).reshape((-1, 1))
        #self.init_cov = torch.diag(torch.tensor([100.0, 100.0, 25.0, 25.0]))

        self.init_cov = torch.zeros((self.x_dim, self.x_dim))
        xishu=1
        xx=xishu*100
        yy=xishu*10
        self.init_cov[0, 0] = xx**2
        self.init_cov[1, 1] = xx**2
        self.init_cov[2, 2] = xx**2
        self.init_cov[3, 3] = yy**2
        self.init_cov[4, 4] = yy**2
        self.init_cov[5, 5] = yy**2
        self.sensor_center = torch.tensor([2000.0, 2000.0,2000.0])  # 圆周运动圆心
        self.sensor_radius = torch.tensor(2000.0,dtype=torch.float32)  # 圆周运动半径
        self.sensor_omega = torch.tensor(3.6 * math.pi / 180)  # 角速度（1度/秒 → 弧度/秒）

    def generate_data(self):
        self.save_path = './.data/syntheticNL/'
        if not os.path.exists(self.save_path):
            os.mkdir(self.save_path)      

        if self.mode == 'train':
            self.seq_len = int(self.config['train_seq_len'])
            self.num_data = int(self.config['train_seq_num'])
            self.save_path += 'train/'
            if not os.path.exists(self.save_path):
                os.mkdir(self.save_path)      
        elif self.mode == 'valid':
            self.seq_len = int(self.config['valid_seq_len'])
            self.num_data = int(self.config['valid_seq_num'])
            self.save_path += 'valid/'      
            if not os.path.exists(self.save_path):
                os.mkdir(self.save_path) 
        elif self.mode == 'test':
            self.seq_len = int(self.config['test_seq_len'])
            self.num_data = int(self.config['test_seq_num'])
            self.save_path += 'test/'      
            if not os.path.exists(self.save_path):
                os.mkdir(self.save_path) 
        else:
            raise NotImplementedError()

        sensor_theta = torch.tensor(-2.341, dtype=torch.float32)

        state_mtx = torch.zeros((self.num_data, self.x_dim, self.seq_len))
        sensor_pos_mtx = torch.zeros((self.num_data, 3, self.seq_len), dtype=torch.float32)
        obs_mtx = torch.zeros((self.num_data, self.y_dim, self.seq_len))
        with torch.no_grad():
            for i in range(self.num_data):
                x_pos = torch.distributions.uniform.Uniform(1000, 3000.0).sample()
                y_pos = torch.distributions.uniform.Uniform(1000.0, 3000).sample()
                z_pos = torch.distributions.uniform.Uniform(1000.0, 3000).sample()
                x_vel = torch.distributions.uniform.Uniform(-20, 20.0).sample()
                y_vel = torch.distributions.uniform.Uniform(-20, 20.0).sample()
                z_vel = torch.distributions.uniform.Uniform(-20, 20.0).sample()
                self.init_state = torch.tensor([x_pos, y_pos,z_pos, x_vel, y_vel,z_vel]).reshape((-1, 1))


                if i % 100 == 0 :
                    print(f'Saving {i} / {self.num_data} at {self.save_path}')
                state_tmp = torch.zeros((self.x_dim, self.seq_len))
                obs_tmp = torch.zeros((self.y_dim, self.seq_len))
                state_last = torch.clone(self.init_state)
                sensor_pos_tmp = torch.zeros((3, self.seq_len), dtype=torch.float32)
                for j in range(self.seq_len):
                    sensor_theta += self.sensor_omega
                    # 计算当前传感器位置
                    sensor_pos = torch.tensor([
                        self.sensor_center[0] + self.sensor_radius * torch.cos(sensor_theta),
                        self.sensor_center[1] + self.sensor_radius * torch.sin(sensor_theta),
                        self.sensor_center[2]
                    ], dtype=torch.float32).reshape((-1, 1))
                    sensor_pos_tmp[:, j] = sensor_pos.reshape(-1)
                    current_model = self.models_CT1
                    x = self.next_state(state_last, current_model)
                    state_last = torch.clone(x)
                    y = self.observe(sensor_pos,x)
                    state_tmp[:,j] = x.reshape(-1)
                    obs_tmp[:,j] = y.reshape(-1)
                state_mtx[i] = state_tmp
                obs_mtx[i] = obs_tmp
                sensor_pos_mtx[i] = sensor_pos_tmp
        torch.save(state_mtx, self.save_path + 'state.pt')
        torch.save(obs_mtx, self.save_path + 'obs.pt')
        torch.save(sensor_pos_mtx, self.save_path + 'sensor_pos.pt')
    def f(self, x):
        # x는 column vector
        return torch.matmul(self.F, x)

    def g(self, sensor_pos, x):
        px, py, pz = x[0], x[1], x[2]
        sx, sy, sz = sensor_pos
        dx = px - sx
        dy = py - sy
        dz = pz - sz

        bearing = torch.atan2(dy, dx)  # 方位角
        r = torch.sqrt(dx ** 2 + dy ** 2 + dz ** 2)  # 距离
        elevation = torch.asin(dz / r)  # 俯仰角

        return torch.stack([bearing, elevation])



    def Jacobian_f(self, x):
        return self.F

    def Jacobian_g(self, sensor_pos, x):
        px, py, pz = x[0], x[1], x[2]
        sx, sy, sz = sensor_pos

        dx = px - sx
        dy = py - sy
        dz = pz - sz

        rho2 = dx ** 2 + dy ** 2 + dz ** 2
        rho = torch.sqrt(rho2)
        rho_xy2 = dx ** 2 + dy ** 2

        # H 是 2×6
        H = torch.zeros(2, 6, dtype=x.dtype)

        # --- 方位角 partial derivatives ---
        H[0, 0] = -dy / rho_xy2  # d(atan2(dy,dx))/d(px)
        H[0, 1] = dx / rho_xy2  # d(atan2(dy,dx))/d(py)
        H[0, 2] = 0  # 不依赖 z

        # --- elevation partial derivatives ---
        denom = rho * torch.sqrt(rho_xy2)

        H[1, 0] = -dx * dz / denom
        H[1, 1] = -dy * dz / denom
        H[1, 2] = rho_xy2 / denom

        # 对速度偏导均为 0
        # H[:, 3:] = 0 already

        return H


