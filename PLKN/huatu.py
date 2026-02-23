import torch
import matplotlib.pyplot as plt
import os
import numpy as np

# 加载最新生成的数据（确保路径对应新数据）
data_path = './.data/syntheticNL/train/'  # 可改为valid或test
state_mtx = torch.load(os.path.join(data_path, 'state.pt'))
obs_mtx = torch.load(os.path.join(data_path, 'obs.pt'))

# 获取数据基本信息
num_samples = state_mtx.shape[0]
seq_len = state_mtx.shape[2]

# 选择目标样本（第一个样本，聚焦观察轨迹细节）
target_sample_idx = 0
target_state_x = state_mtx[target_sample_idx, 0, :].numpy()
target_state_y = state_mtx[target_sample_idx, 1, :].numpy()

# 适配新速度（0-100m/s）：调整放大策略，平衡空间范围和运动距离
x_min, x_max = target_state_x.min(), target_state_x.max()
y_min, y_max = target_state_y.min(), target_state_y.max()

# 计算运动范围，扩展8%（速度降低后，适当增大扩展比例避免轨迹过窄）
x_range = x_max - x_min
y_range = y_max - y_min
x_pad = x_range * 0.08 if x_range != 0 else 3000.0  # 兜底扩展3000m（适配中等速度）
y_pad = y_range * 0.08 if y_range != 0 else 3000.0

# 设定放大后的坐标轴范围
zoom_xlim = [x_min - x_pad, x_max + x_pad]
zoom_ylim = [y_min - y_pad, y_max + y_pad]

# 打印关键尺度信息，便于确认
print(f"New Data Scale: Position (0-200000m), Velocity (0-100m/s)")
print(f"Zoomed Area for Sample {target_sample_idx}:")
print(f"X ∈ [{zoom_xlim[0]:.0f}, {zoom_xlim[1]:.0f}] m (Range: {zoom_xlim[1] - zoom_xlim[0]:.0f} m)")
print(f"Y ∈ [{zoom_ylim[0]:.0f}, {zoom_ylim[1]:.0f}] m (Range: {zoom_ylim[1] - zoom_ylim[0]:.0f} m)")

# 创建图形（适配大空间细节展示）
fig, ax = plt.subplots(figsize=(14, 10))

# 循环绘制所有序列，突出目标样本
for sample_idx in range(num_samples):
    state_x = state_mtx[sample_idx, 0, :].numpy()
    state_y = state_mtx[sample_idx, 1, :].numpy()
    obs_x = obs_mtx[sample_idx, 0, :].numpy()
    obs_y = obs_mtx[sample_idx, 1, :].numpy()

    # 其他样本：浅灰色淡化处理，避免干扰目标轨迹
    if sample_idx != target_sample_idx:
        ax.plot(state_x, state_y, color='#F5F5F5', linewidth=0.3, alpha=0.2, zorder=1)
        ax.scatter(obs_x, obs_y, color='#DDDDDD', s=1, alpha=0.1, marker='.', zorder=2)
    # 目标样本：高亮展示，清晰呈现100个时刻连续轨迹
    else:
        # 轨迹线：粗线+鲜明红色，确保运动趋势可见
        ax.plot(state_x, state_y, color='#DC3545', linewidth=2.2, alpha=1.0, label='Target Trajectory (100 Timesteps)',
                zorder=5)
        # 量测值：蓝色圆点+适中大小，突出观测点与轨迹的偏差
        ax.scatter(obs_x, obs_y, color='#17A2B8', s=18, alpha=0.9, marker='o', edgecolors='white', linewidth=0.5,
                   label='Measurements', zorder=6)
        # 起点和终点：醒目标记，明确轨迹方向
        ax.scatter(state_x[0], state_y[0], color='#28A745', s=140, marker='o', edgecolors='black', linewidth=1,
                   label='Start Point', zorder=7)
        ax.scatter(state_x[-1], state_y[-1], color='#FFC107', s=140, marker='s', edgecolors='black', linewidth=1,
                   label='End Point', zorder=7)

# 设置放大后的坐标轴范围
ax.set_xlim(zoom_xlim)
ax.set_ylim(zoom_ylim)

# 英文标签和标题（标注最新数据尺度）
ax.set_xlabel('X Position (m)', fontsize=14)
ax.set_ylabel('Y Position (m)', fontsize=14)
ax.set_title(f'Zoomed View: Target Trajectory (Sample {target_sample_idx}) - Position (0-200000m), Velocity (0-100m/s)',
             fontsize=16, fontweight='bold')
ax.legend(loc='upper right', fontsize=12)
ax.grid(True, alpha=0.4, linestyle='--')
ax.set_aspect('equal', adjustable='box')

# 高分辨率保存，避免大空间下细节模糊
plt.tight_layout()
plt.savefig('zoomed_trajectory_latest_data_scale.png', dpi=600, bbox_inches='tight')
plt.show()

print(f"Zoomed plot saved successfully! Adapted to latest data scale.")