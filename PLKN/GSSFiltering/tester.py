import math
import torch
from GSSFiltering.filtering import Extended_Kalman_Filter, KalmanNet_Filter, KalmanNet_Filter_v2, Split_KalmanNet_Filter,True_Kalman_Filter, Cholesky_KalmanNet_Filter
import time
from datetime import timedelta
import torch.nn.init as init
print_num = 25
import configparser
config = configparser.ConfigParser()
config.read('./config.ini')
transition_model_hidden_dim = int(config['SyntheticNL']['transition_model_hidden_dim'])
class Tester():
    def __init__(self, filter, data_path, model_path, is_validation=False, is_mismatch=False):
        # Example:
        #   data_path = './.data/syntheticNL/test/(true)
        #   model_path = './.model_saved/(syntheticNL) Split_KalmanNet_5000.pt'

        if isinstance(filter, Extended_Kalman_Filter):
            self.result_path = 'EKF '
        if isinstance(filter, KalmanNet_Filter):
            self.result_path = 'KF v1 '
        if isinstance(filter, KalmanNet_Filter_v2):
            self.result_path = 'KF v2 '
        if isinstance(filter, Split_KalmanNet_Filter):
            self.result_path = 'SKF '
        if isinstance(filter, True_Kalman_Filter):
            self.result_path = 'TRUE_EKF '
        if isinstance(filter, Cholesky_KalmanNet_Filter):
            self.result_path = 'CKN '

        self.filter = filter
        if not isinstance(filter, (Extended_Kalman_Filter, True_Kalman_Filter)):
            if isinstance(filter, (Split_KalmanNet_Filter, KalmanNet_Filter_v2,Cholesky_KalmanNet_Filter)):
                self.filter.kf_net = torch.load(model_path)
                self.filter.kf_net.initialize_hidden()
            else:
                checkpoint = torch.load(model_path)
                self.filter.kf_net.load_state_dict(checkpoint["model_state"])
                self.filter.tm.load_state_dict(checkpoint["model_pre_state"])
                self.filter.kf_net.initialize_hidden()
                self.filter.tm.hidden_state = torch.rand(1, transition_model_hidden_dim)
                init.xavier_normal_(self.filter.tm.hidden_state)
                self.filter.kf_net.eval()  # 关键：关闭kf_net的dropout
                self.filter.tm.eval()  # 关键：如果tm包含dropout，也需要关闭
        self.x_dim = self.filter.x_dim
        self.y_dim = self.filter.y_dim
        self.data_path = data_path
        self.model_path = model_path
        self.is_validation = is_validation
        self.is_mismatch = is_mismatch

        self.loss_fn = torch.nn.MSELoss()

        self.data_x = torch.load(data_path + 'state.pt')
        self.data_y = torch.load(data_path + 'obs.pt')
        self.F_truth = torch.load(data_path + 'F.pt')
        self.data_sensor_pos = torch.load(data_path + 'sensor_pos.pt')
        self.data_num = self.data_x.shape[0]
        self.seq_len = self.data_x.shape[2]
        assert(self.x_dim == self.data_x.shape[1])
        assert(self.y_dim == self.data_y.shape[1])
        assert(self.seq_len == self.data_y.shape[2])
        assert(self.data_num == self.data_y.shape[0])

        x_hat = torch.zeros_like(self.data_x)
        P_hat = torch.zeros(
            self.data_num,  # 样本数
            self.x_dim,  # 状态维度（协方差矩阵行）
            self.x_dim,  # 状态维度（协方差矩阵列）
            self.seq_len,  # 时间步
        )
        #self.filter.eval()
        start_time = time.monotonic()

        with torch.no_grad():
            for i in range(self.data_num):
                if i % print_num == 0:
                    if self.is_validation:
                        print(f'Validating {i} / {self.data_num} of {self.model_path}')
                    else:
                        print(f'Testing {i} / {self.data_num} of {self.model_path}')
                
                #self.filter.state_post = self.data_x[i,:,0].reshape((-1,1))
                if isinstance(filter, Extended_Kalman_Filter):
                    #self.filter.state_post = self.data_x[i, :, 0].reshape((-1, 1)).repeat(1, 3).clone()

                    self.filter.state_post = self.data_x[i, :, 0].reshape((-1, 1))+torch.linalg.cholesky(self.filter.init_cov) @ torch.randn(self.x_dim, 1)
                else:
                    self.filter.state_post = self.data_x[i,:,0].reshape((-1,1))+torch.linalg.cholesky(self.filter.init_cov) @ torch.randn(self.x_dim, 1)
                # if not self.is_mismatch:
                #     self.filter.GSSModel.set_v_dB(30)
                #     self.filter.R = self.filter.GSSModel.cov_r
                for ii in range(1, self.seq_len):
                    # if not self.is_mismatch:
                    #     # if ii % 100 == 1:
                    #     if ii % 10 == 1:
                    #         # print(f'Before v_dB = {self.filter.GSSModel.v_dB}')
                    #         # self.filter.GSSModel.set_v_dB((self.filter.GSSModel.v_dB + 10) % 50)
                    #         self.filter.GSSModel.set_v_dB((self.filter.GSSModel.v_dB + 1) % 50)
                    #         self.filter.R = self.filter.GSSModel.cov_r
                    #         # print(f'After v_dB = {self.filter.GSSModel.v_dB}')
                   # F_single =
                    self.filter.filtering(self.data_y[i,:,ii].reshape((-1,1)),self.data_sensor_pos[i,:,ii])
                x_hat[i] = self.filter.state_history[:,-self.seq_len:] #估计值
                P=self.filter.cov_history.permute(1, 2, 0)
                P_hat[i] = P[:, :, -self.seq_len:]
                self.filter.reset(clean_history=False)

            end_time = time.monotonic()
            time_sum=(end_time - start_time)/self.data_num

            torch.save(x_hat, data_path + self.result_path + 'x_hat.pt')
            prediction_error = self.data_x[:, :, 1:] - x_hat[:, :, 1:]  # 预测误差

            loss = self.loss_fn(self.data_x[:,:,1:], x_hat[:,:,1:])

            # loss = self.loss_fn(self.data_x[:,[0,3],1:], x_hat[:,[0,3],1:])
            loss_dB = 10*torch.log10(loss)
            # import matplotlib.pyplot as plt
            # data_x_2d = self.data_x[0, :2, 2:]
            # x_hat_2d = x_hat[0, :2, 2:]
            # plt.figure(figsize=(10, 6))
            # plt.plot(data_x_2d[0], data_x_2d[1], label="self.data_x", linestyle='-', marker='o', color='b')
            # plt.plot(x_hat_2d[0], x_hat_2d[1], label="x_hat", linestyle='--', marker='x', color='r')
            # plt.show()
            print(f'loss  = {loss:.4f}')


            # Compute loss at instantaneous time
            self.loss_instant = torch.zeros(self.data_x[:,:,1:].shape[-1])
            self.loss_instant_pos = torch.zeros(self.data_x[:,0:2,1:].shape[-1])
            self.loss_instant_vel = torch.zeros(self.data_x[:,3:5,1:].shape[-1])
            for i in range(self.data_x[:,:,1:].shape[-1]):
                self.loss_instant[i] = torch.sqrt(self.loss_fn(self.data_x[:, :, i+1], x_hat[:, :, i+1]))
                self.loss_instant_pos[i] = torch.sqrt(self.loss_fn(self.data_x[:, 0:3, i+1], x_hat[:, 0:3, i+1]))
                self.loss_instant_vel[i] = torch.sqrt(self.loss_fn(self.data_x[:, 3:6, i + 1], x_hat[:,3:6, i + 1]))
            self.loss_instant_dB = 10*torch.log10(self.loss_instant)

        P_diag = P_hat.diagonal(dim1=1, dim2=2)
        P_diag = P_diag.permute(0, 2, 1)
        self.Empirical_STD = torch.std(prediction_error, dim=0)
        self.mean_std = torch.sqrt(torch.mean(P_diag[:, :, 1:], dim=0))
        self.loss = loss
        MSE_per_time = torch.mean((self.Empirical_STD - self.mean_std) ** 2, dim=0)
        overall_PMSE = torch.mean(MSE_per_time)
        self.lossP=torch.sqrt(overall_PMSE)
        self.time = time_sum
