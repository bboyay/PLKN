from GSSFiltering.model import SyntheticNLModel
from GSSFiltering.filtering import Extended_Kalman_Filter,True_Kalman_Filter
from GSSFiltering.filtering import KalmanNet_Filter, Split_KalmanNet_Filter, KalmanNet_Filter_v2, Cholesky_KalmanNet_Filter
from GSSFiltering.trainer import Trainer
from GSSFiltering.tester import Tester
import numpy as np
import configparser
import os
import torch
from GSSFiltering.compute_PCRLB import compute_PCRLB
from torch.utils.tensorboard import SummaryWriter
if not os.path.exists('./.results'):
    os.mkdir('./.results')

config = configparser.ConfigParser()
config.read('./config.ini')
save_num = int(config['Train']['valid_period'])
TRAIN = True
#TRAIN = False
writer = SummaryWriter(log_dir = "./runs/experiment_ckn")
if TRAIN:
    SyntheticNLModel(mode='train').generate_data()
    SyntheticNLModel(mode='valid').generate_data()
SyntheticNLModel(mode='test').generate_data()

train_iter = int(config['Train']['train_iter'])

# S_KalmanNet
test_list = ['best']

loss_list_Kalman = []
loss_list_Kalman_v2 = []
loss_list_Split = []
loss_ekf = []
loss_truth = []
loss_list_CKN = []
valid_loss_Kalman = []
valid_loss_Kalman_v2 = []
valid_loss_Split = []
valid_loss_CKN = []
time_list_Kalman = []
time_list_Kalman_v2 = []
time_list_Split = []
time_ekf = []
time_list_CKN = []
time_truth=[]
lossP_list_Kalman = []
lossP_list_Kalman_v2 = []
lossP_list_Split = []
lossP_ekf = []
lossP_truth = []
lossP_list_CKN = []
if TRAIN:
    # KalmanNet
    trainer_kalman = Trainer(
        dnn=KalmanNet_Filter(
            SyntheticNLModel(mode='train')), 
        data_path='./.data/syntheticNL/train/', 
        save_path='(syntheticNL) KalmanNet.pt',
        mode=0)
    # trainer_kalman.batch_size = batch_size
    # trainer_kalman.alter_num = alter_num

    # KalmanNet (architecture 2)
    trainer_kalman_v2 = Trainer(
        dnn=KalmanNet_Filter_v2(
            SyntheticNLModel(mode='train')),
        data_path='./.data/syntheticNL/train/',
        save_path='(syntheticNL, v2) KalmanNet.pt',
        mode=0)
    # trainer_kalman_v2.batch_size = batch_size
    # trainer_kalman_v2.alter_num = alter_num    

    # S_KalmanNet 
    trainer_split = Trainer(
        dnn=Split_KalmanNet_Filter(
            SyntheticNLModel (mode='train')),
        data_path='./.data/syntheticNL/train/', 
        save_path='(syntheticNL) Split_KalmanNet.pt',
        mode=1)
    # trainer_split.batch_size = batch_size
    # trainer_split.alter_num = alter_num    
    trainer_ckn = Trainer(
        dnn=Cholesky_KalmanNet_Filter(
            SyntheticNLModel(mode='train')),
        data_path='./.data/syntheticNL/train/',
        save_path='(SyntheticNL) Cholesky-KalmanNet.pt',
        mode=1)
    
    for i in range(train_iter):

        trainer_split.train_batch()
        trainer_split.dnn.reset(clean_history=True)      
        if trainer_split.train_count % trainer_split.save_num == 0:
            trainer_split.validate(
                Tester(
                        filter = Split_KalmanNet_Filter(
                            SyntheticNLModel(mode='valid')), 
                        data_path = './.data/syntheticNL/valid/',
                        model_path = './.model_saved/(syntheticNL) Split_KalmanNet_' + str(trainer_split.train_count) + '.pt',
                        is_validation=True
                        )    
            )
            valid_loss_Split += [trainer_split.valid_loss]   
            
        trainer_ckn.train_batch()
        trainer_ckn.dnn.reset(clean_history=True)
        if trainer_ckn.train_count % trainer_ckn.save_num == 0:
            trainer_ckn.validate(
                Tester(
                    filter=Cholesky_KalmanNet_Filter(
                        SyntheticNLModel(mode='valid')),
                    data_path='./.data/syntheticNL/valid/',
                    model_path='./.model_saved/(SyntheticNL) Cholesky-KalmanNet_' + str(
                        trainer_ckn.train_count) + '.pt',
                    is_validation=True
                )
            )
            valid_loss_CKN += [trainer_ckn.train_loss.item()]
    
        
        trainer_kalman.train_batch()
        trainer_kalman.dnn.reset(clean_history=True)
        writer.add_scalar('Loss/Train/kalmannet', trainer_kalman.train_loss.item(), i + 1)
        if trainer_kalman.train_count % trainer_kalman.save_num == 0:
            trainer_kalman.validate(
                Tester(
                        filter = KalmanNet_Filter(
                            SyntheticNLModel(mode='valid')), 
                        data_path = './.data/syntheticNL/valid/',
                        model_path = './.model_saved/(syntheticNL) KalmanNet_' + str(trainer_kalman.train_count) + '.pt',
                        is_validation=True
                        )    
            )
            valid_loss_Kalman += [trainer_kalman.valid_loss]
            writer.add_scalar('Loss/Valid/kalmannet', trainer_kalman.valid_loss, i + 1)


        trainer_kalman_v2.train_batch()
        trainer_kalman_v2.dnn.reset(clean_history=True)
        if trainer_kalman_v2.train_count % trainer_kalman_v2.save_num == 0:
            trainer_kalman_v2.validate(
                Tester(
                        filter = KalmanNet_Filter_v2(
                            SyntheticNLModel(mode='valid')),
                        data_path = './.data/syntheticNL/valid/',
                        model_path = './.model_saved/(syntheticNL, v2) KalmanNet_' + str(trainer_kalman_v2.train_count) + '.pt',
                        is_validation=True
                        )
            )
            valid_loss_Kalman_v2 += [trainer_kalman_v2.valid_loss]



    validator_ekf = Tester(
                filter = Extended_Kalman_Filter(
                    SyntheticNLModel(mode='valid')), 
                data_path = './.data/syntheticNL/valid/',
                model_path = 'EKF'
                )   
    loss_ekf = [validator_ekf.loss.item()]

    np.save('./.results/valid_loss_ekf.npy', np.array(loss_ekf))
    np.save('./.results/valid_loss_kalman.npy', np.array(valid_loss_Kalman))
    np.save('./.results/valid_loss_kalman_v2.npy', np.array(valid_loss_Kalman_v2))
    np.save('./.results/valid_loss_split.npy', np.array(valid_loss_Split))

 
tester_ekf = Tester(
            filter = Extended_Kalman_Filter(
                SyntheticNLModel(mode='test')), 
            data_path = './.data/syntheticNL/test/',
            model_path = 'EKF'
            )   
loss_ekf = [tester_ekf.loss.item()]
lossP_ekf = [tester_ekf.lossP.item()]
time_ekf = [tester_ekf.time]
print(loss_ekf)
tester_truth = Tester(
            filter =True_Kalman_Filter(
                SyntheticNLModel(mode='test')),
            data_path = './.data/syntheticNL/test/',
            model_path = 'TRUE_EKF'
            )
loss_truth = [tester_truth.loss.item()]
lossP_truth = [tester_truth.lossP.item()]
time_truth= [tester_truth.time]

data_x = torch.load('./.data/syntheticNL/test/' + 'state.pt')
data_sensor_pos = torch.load('./.data/syntheticNL/test/' + 'sensor_pos.pt')
F=tester_truth.filter.GSSModel.models_CT1
Q=tester_truth.filter.GSSModel.cov_q
R=tester_truth.filter.GSSModel.cov_r
P0=tester_truth.filter.GSSModel.init_cov
xdim=tester_truth.filter.GSSModel.x_dim

K = data_x.shape[2] # 假设 K 是时刻数
RMSE_total, RMSE_pos, RMSE_vel = compute_PCRLB(
    F, Q, R, data_x, data_sensor_pos, K, xdim, P0
)
for elem in test_list:

    tester_kf = Tester(
                filter = KalmanNet_Filter(
                    SyntheticNLModel(mode='test')), 
                data_path = './.data/syntheticNL/test/',
                model_path = './.model_saved/(syntheticNL) KalmanNet_' + elem + '.pt'
                )
    loss_list_Kalman += [tester_kf.loss.item()]
    lossP_list_Kalman += [tester_kf.lossP.item()]
    time_list_Kalman+=[tester_kf.time]
    tester_kf2 = Tester(
                filter = KalmanNet_Filter_v2(
                    SyntheticNLModel(mode='test')),
                data_path = './.data/syntheticNL/test/',
                model_path = './.model_saved/(syntheticNL, v2) KalmanNet_' + elem + '.pt'
                )
    loss_list_Kalman_v2 += [tester_kf2.loss.item()]
    lossP_list_Kalman_v2 += [tester_kf2.lossP.item()]
    time_list_Kalman_v2 += [tester_kf2.time]
    tester_skf = Tester(
                filter = Split_KalmanNet_Filter(
                    SyntheticNLModel(mode='test')), 
                data_path = './.data/syntheticNL/test/',
                model_path = './.model_saved/(syntheticNL) Split_KalmanNet_' + elem + '.pt'
                )
    loss_list_Split += [tester_skf.loss.item()]
    lossP_list_Split += [tester_skf.lossP.item()]
    time_list_Split += [tester_skf.time]

    tester_ckn = Tester(
        filter=Cholesky_KalmanNet_Filter(
            SyntheticNLModel(mode='test')),
        data_path='./.data/SyntheticNL/test/',
        model_path='./.model_saved/(SyntheticNL) Cholesky-KalmanNet_' + elem + '.pt'
    )
    loss_list_CKN += [tester_ckn.loss.item()]
    lossP_list_CKN += [tester_ckn.lossP.item()]
    time_list_CKN += [tester_ckn.time]


writer.close()

import matplotlib.pyplot as plt

# Assuming these are lists/arrays of loss values at each time step
loss_instant_ekf = tester_ekf.loss_instant
loss_instant_truth = tester_truth.loss_instant
loss_instant_kalman = tester_kf.loss_instant
loss_instant_kalman_v2 = tester_kf2.loss_instant
loss_instant_split = tester_skf.loss_instant
loss_instant_CKN = tester_ckn.loss_instant
# Plotting each loss over time
plt.figure(figsize=(10, 6))
# EKF Loss Plot
plt.plot(loss_instant_ekf, label='IMM Loss')
# True Kalman Filter Loss Plot
plt.plot(loss_instant_truth, label='True Kalman Filter Loss')
# KalmanNet Loss Plot
plt.plot(loss_instant_kalman, label='proposed Loss')
# KalmanNet_v2 Loss Plot
plt.plot(loss_instant_kalman_v2, label='KalmanNet Loss')
# Split KalmanNet Loss Plot
plt.plot(loss_instant_split, label='Split KalmanNet Loss')
plt.plot(loss_instant_CKN, label='CKN KalmanNet Loss')
plt.plot(RMSE_total[1:], label='PCRLB', linestyle='--', color='black')
# Adding Labels and Title
plt.xlabel('Time Step')
plt.ylabel('Loss')
plt.title('Instantaneous Loss for Different Models')
# Displaying the Legend
plt.legend()
# Display the Plot

plt.savefig('./loss_plot.jpg')
plt.show()
plt.figure(figsize=(10, 6))
plt.plot(tester_ekf.loss_instant_pos, label='EKF Pos RMSE')
plt.plot(tester_truth.loss_instant_pos, label='True KF Pos RMSE')
plt.plot(tester_kf.loss_instant_pos, label='KalmanNet Pos RMSE')
plt.plot(tester_kf2.loss_instant_pos, label='KalmanNet_v2 Pos RMSE')
plt.plot(tester_skf.loss_instant_pos, label='Split KalmanNet Pos RMSE')
plt.plot(tester_ckn.loss_instant_pos, label='CKN Pos RMSE')
plt.plot(RMSE_pos[1:], label='PCRLB Pos RMSE', linestyle='--', color='black')
plt.xlabel('Time Step')
plt.ylabel('Position RMSE')
plt.title('Position RMSE for Different Filters')
plt.legend()
plt.savefig('./pos_RMSE_plot.jpg')
plt.show()


# 速度 RMSE 图
plt.figure(figsize=(10, 6))
plt.plot(tester_ekf.loss_instant_vel, label='EKF Vel RMSE')
plt.plot(tester_truth.loss_instant_vel, label='True KF Vel RMSE')
plt.plot(tester_kf.loss_instant_vel, label='KalmanNet Vel RMSE')
plt.plot(tester_kf2.loss_instant_vel, label='KalmanNet_v2 Vel RMSE')
plt.plot(tester_skf.loss_instant_vel, label='Split KalmanNet Vel RMSE')
plt.plot(tester_ckn.loss_instant_vel, label='CKN Vel RMSE')
plt.plot(RMSE_vel[1:], label='PCRLB Vel RMSE', linestyle='--', color='black')
plt.xlabel('Time Step')
plt.ylabel('Velocity RMSE')
plt.title('Velocity RMSE for Different Filters')
plt.legend()
plt.savefig('./vel_RMSE_plot.jpg')
plt.show()
loss_truth = torch.tensor(loss_truth)
loss_ekf = torch.tensor(loss_ekf)
loss_list_Kalman = torch.tensor(loss_list_Kalman)
loss_list_Kalman_v2 = torch.tensor(loss_list_Kalman_v2)
loss_list_Split = torch.tensor(loss_list_Split)
loss_list_CKN = torch.tensor(loss_list_CKN)

print(f"loss_list_truth = {loss_truth.sqrt()}|P = {lossP_truth} | 耗时：{time_truth[0]:.4f} 秒")
print(f"loss_list_ekf = {loss_ekf.sqrt()}|P = {lossP_ekf} | 耗时：{time_ekf[0]:.4f} 秒")
print(f"loss_list_proposed = {loss_list_Kalman.sqrt()}|P = {lossP_list_Kalman} | 耗时：{time_list_Kalman[0]:.4f} 秒")
print(f"loss_list_kalmannet = {loss_list_Kalman_v2.sqrt()}|P = {lossP_list_Kalman_v2} | 耗时：{time_list_Kalman_v2[0]:.4f} 秒")
print(f"loss_list_splitkalmannet = {loss_list_Split.sqrt()}|P = {lossP_list_Split} | 耗时：{time_list_Split[0]:.4f} 秒")
print(f"loss_list_CKN = {loss_list_CKN.sqrt()}|P = {lossP_list_CKN} | 耗时：{time_list_CKN[0]:.4f} 秒")
RMSE_avg = torch.sqrt((RMSE_total[1:] ** 2).mean())
RMSE_pro = torch.sqrt((loss_instant_kalman[1:] ** 2).mean())
print(f"PCRLB = {RMSE_avg:.4f}")
print(f"Pro = {RMSE_pro:.4f}")



ckn_empirical = tester_ckn.Empirical_STD
ckn_mean = tester_ckn.mean_std

# True KF 数据
truth_empirical = tester_truth.Empirical_STD
truth_mean = tester_truth.mean_std

# Proposed 数据（KalmanNet，对应tester_kf）
proposed_empirical = tester_kf.Empirical_STD
proposed_mean = tester_kf.mean_std



y_labels = ['x position (m)', 'y position (m)','z position (m)', 'x vel (m/s)', 'y vel (m/s)','z vel (m/s)']
# 时间步（1-99，对应x轴）
time_steps = np.arange(1, 100)

# 定义4个维度的名称（按顺序：p_x、p_y、v_x、v_y）

# 2. 创建4个子图（2行2列，对应4个维度）
fig, axes = plt.subplots(2, 3, figsize=(14, 10))
axes = axes.flatten()  # 转为一维列表，方便循环

# 3. 逐个维度绘图（每个维度1个子图，按p_x→p_y→v_x→v_y顺序）
for dim in range(6):
    ax = axes[dim]

    # 绘制True KF（蓝色：实线=真实误差标准差，虚线=估计误差标准差）
    ax.plot(time_steps, truth_empirical[dim], color='blue', linestyle='-', linewidth=2,
            label='KF(perfect) - True Error Std')
    ax.plot(time_steps, truth_mean[dim], color='blue', linestyle='--', linewidth=2,
            label='KF(perfect) - Estimated Error Std')

    # 绘制Proposed（橙色：实线=真实误差标准差，虚线=估计误差标准差）
    ax.plot(time_steps, proposed_empirical[dim], color='orange', linestyle='-', linewidth=2,
            label='Proposed - True Error Std')
    ax.plot(time_steps, proposed_mean[dim], color='orange', linestyle='--', linewidth=2,
            label='Proposed - Estimated Error Std')

    # 绘制CKN（紫色：实线=真实误差标准差，虚线=估计误差标准差）
    ax.plot(time_steps, ckn_empirical[dim], color='purple', linestyle='-', linewidth=2,
            label='Cholesky-KalmanNet - True Error Std')
    ax.plot(time_steps, ckn_mean[dim], color='purple', linestyle='--', linewidth=2,
            label='Cholesky-KalmanNet - Estimated Error Std')

    # 绘制Split-KalmanNet（绿色：实线=真实误差标准差，虚线=估计误差标准差）（新增）
    # ax.plot(time_steps, split_empirical[dim], color='red', linestyle='-', linewidth=2,
    #         label='Split-KalmanNet - True Error Std')
    # ax.plot(time_steps, split_mean[dim], color='red', linestyle='--', linewidth=2,
    #         label='Split-KalmanNet - Estimated Error Std')

    # 子图配置
    ax.set_ylabel(y_labels[dim], fontsize=10)  # 动态设置纵坐标文本
    ax.set_xlabel('Time Step', fontsize=10)

    ax.legend(fontsize=8, loc='best')  # 自动选择最佳图例位置
    ax.grid(alpha=0.3)  # 网格线增强可读性
    ax.set_xlim(1, 99)  # 固定x轴范围

# 调整子图间距，避免标签重叠
plt.tight_layout()

# 保存高清图片
plt.savefig('./std_comparison_4dims.jpg', dpi=300, bbox_inches='tight')
plt.show()