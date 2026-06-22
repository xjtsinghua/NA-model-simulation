"""
绘制所有轨迹的平均加速度、最大速度、最小TTC分布
每个CSV文件中不同车辆对应不同轨迹（按track_id分组）
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['axes.unicode_minus'] = False

phd_data_dir = os.path.expanduser('~/lasvsim/deploy/phd_data')
output_dir = os.path.join(phd_data_dir, 'statistics')
os.makedirs(output_dir, exist_ok=True)

csv_files = glob.glob(os.path.join(phd_data_dir, '**', 'trajectory_*.csv'), recursive=True)
csv_files = [f for f in csv_files if 'statistics' not in f]
print(f"找到 {len(csv_files)} 个CSV文件\n")

trajectory_stats = []
for csv_file in csv_files:
    try:
        df = pd.read_csv(csv_file)
        scenario = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(csv_file))))
        timestamp = os.path.basename(os.path.dirname(os.path.dirname(csv_file)))
        task_folder = os.path.basename(os.path.dirname(csv_file))
        task_id = task_folder.replace('task_', '')
        
        # 按track_id分组统计
        for track_id, group in df.groupby('track_id'):
            # 速度处理
            u_data = group['u'].dropna()
            u_data = u_data[(u_data > 0) & (u_data < u_data.quantile(0.99))]
            max_u = u_data.max() if len(u_data) > 0 else np.nan
            
            # 加速度处理（使用ctrl_acc）
            acc_data = group['ctrl_acc'].dropna()
            acc_data = acc_data[(acc_data != 0) & (abs(acc_data) < abs(acc_data).quantile(0.99))]
            mean_acc = acc_data.mean() if len(acc_data) > 0 else np.nan
            
            # TTC处理
            ttc_data = group['TTC'].dropna()
            ttc_data = ttc_data[(ttc_data > 0) & (ttc_data < 100)]
            min_ttc = ttc_data.min() if len(ttc_data) > 0 else np.nan
            
            # 期望速度处理（使用target_v）
            target_v_data = group['target_v'].dropna()
            target_v_data = target_v_data[target_v_data > 0]
            target_v = target_v_data.iloc[0] if len(target_v_data) > 0 else np.nan
            
            if not np.isnan(max_u) and len(u_data) > 10:
                trajectory_stats.append({
                    'scenario': scenario,
                    'timestamp': timestamp,
                    'task_id': task_id,
                    'track_id': track_id,
                    'max_u': max_u,
                    'mean_acc': mean_acc,
                    'min_ttc': min_ttc,
                    'target_v': target_v
                })
                
    except Exception as e:
        print(f"✗ 错误: {csv_file} - {e}")

stats_df = pd.DataFrame(trajectory_stats)
print(f"总共提取 {len(stats_df)} 条车辆轨迹\n")

csv_output = os.path.join(output_dir, 'all_track_stats.csv')
stats_df.to_csv(csv_output, index=False, encoding='utf-8-sig')
print(f"[OK] 数据已保存: {csv_output}")

# 绘制分布图
fig, axes = plt.subplots(1, 4, figsize=(20, 5))

# 最大速度分布
max_u_data = stats_df['max_u'].dropna()
max_u_data = max_u_data[max_u_data > 0]
axes[0].hist(max_u_data, bins=30, color='forestgreen', edgecolor='white', alpha=0.7, density=True)
axes[0].axvline(max_u_data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {max_u_data.mean():.2f}')
axes[0].axvline(max_u_data.median(), color='orange', linestyle='--', linewidth=2, label=f'Median: {max_u_data.median():.2f}')
axes[0].set_xlabel('Max Speed (m/s)', fontsize=12)
axes[0].set_ylabel('Probability Density', fontsize=12)
axes[0].set_title('Maximum Speed Distribution', fontsize=14)
axes[0].legend()

# 平均加速度分布
mean_acc_data = stats_df['mean_acc'].dropna()
axes[1].hist(mean_acc_data, bins=30, color='steelblue', edgecolor='white', alpha=0.7, density=True)
axes[1].axvline(mean_acc_data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_acc_data.mean():.3f}')
axes[1].axvline(mean_acc_data.median(), color='orange', linestyle='--', linewidth=2, label=f'Median: {mean_acc_data.median():.3f}')
axes[1].set_xlabel('Mean Acceleration (m/s²)', fontsize=12)
axes[1].set_ylabel('Probability Density', fontsize=12)
axes[1].set_title('Mean Acceleration Distribution', fontsize=14)
axes[1].legend()

# 最小TTC分布
min_ttc_data = stats_df['min_ttc'].dropna()
min_ttc_data = min_ttc_data[min_ttc_data > 0]
axes[2].hist(min_ttc_data, bins=30, color='darkorange', edgecolor='white', alpha=0.7, density=True)
axes[2].axvline(min_ttc_data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {min_ttc_data.mean():.2f}')
axes[2].axvline(min_ttc_data.median(), color='orange', linestyle='--', linewidth=2, label=f'Median: {min_ttc_data.median():.2f}')
axes[2].set_xlabel('Min TTC (s)', fontsize=12)
axes[2].set_ylabel('Probability Density', fontsize=12)
axes[2].set_title('Minimum TTC Distribution', fontsize=14)
axes[2].legend()

# 期望速度分布
target_v_data = stats_df['target_v'].dropna()
target_v_data = target_v_data[target_v_data > 0]
axes[3].hist(target_v_data, bins=30, color='crimson', edgecolor='white', alpha=0.7, density=True)
axes[3].axvline(target_v_data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {target_v_data.mean():.2f}')
axes[3].axvline(target_v_data.median(), color='orange', linestyle='--', linewidth=2, label=f'Median: {target_v_data.median():.2f}')
axes[3].set_xlabel('Target Velocity (m/s)', fontsize=12)
axes[3].set_ylabel('Probability Density', fontsize=12)
axes[3].set_title('Target Velocity Distribution', fontsize=14)
axes[3].legend()

plt.tight_layout()
fig_output = os.path.join(output_dir, 'all_track_stats_distribution.png')
plt.savefig(fig_output, dpi=150, bbox_inches='tight')
print(f"[OK] 分布图已保存: {fig_output}")

# 按场景分组统计
print("\n" + "="*60)
print("按场景分组的统计结果")
print("="*60)
scenario_summary = stats_df.groupby('scenario').agg({
    'max_u': ['mean', 'std', 'count'],
    'mean_acc': ['mean', 'std'],
    'min_ttc': ['mean', 'std'],
    'target_v': ['mean', 'std']
}).round(3)
print(scenario_summary)

# 总体统计
print("\n" + "="*60)
print("总体统计摘要")
print("="*60)
print(f"\n最大速度 (max_u):")
print(f"  均值: {max_u_data.mean():.3f} m/s")
print(f"  标准差: {max_u_data.std():.3f}")
print(f"  范围: [{max_u_data.min():.3f}, {max_u_data.max():.3f}]")

print(f"\n平均加速度 (mean_acc):")
print(f"  均值: {mean_acc_data.mean():.3f} m/s²")
print(f"  标准差: {mean_acc_data.std():.3f}")
print(f"  范围: [{mean_acc_data.min():.3f}, {mean_acc_data.max():.3f}]")

print(f"\n最小TTC (min_ttc):")
print(f"  均值: {min_ttc_data.mean():.3f} s")
print(f"  标准差: {min_ttc_data.std():.3f}")
print(f"  范围: [{min_ttc_data.min():.3f}, {min_ttc_data.max():.3f}]")

print(f"\n期望速度 (target_v):")
print(f"  均值: {target_v_data.mean():.3f} m/s")
print(f"  标准差: {target_v_data.std():.3f}")
print(f"  范围: [{target_v_data.min():.3f}, {target_v_data.max():.3f}]")

print("\n[OK] 完成！")