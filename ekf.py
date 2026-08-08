import numpy as np
import matplotlib.pyplot as plt
import netCDF4 as nc
from scipy.linalg import inv, block_diag
from filterpy.common import Q_discrete_white_noise
import os
import pandas as pd

# 设置中文字体支持（解决中文乱码）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

output_dir = "X:\kailman\jupy-py\pd616\EKF"          # 你想要的目录名，可以改成别的
os.makedirs(output_dir, exist_ok=True)


# =====================================================
# 0. 通用函数库（所有实验共用）
# =====================================================
def calculate_rmse(true_val, current_val):
    """均方根误差"""
    return np.sqrt(np.mean((true_val - current_val) ** 2))

def wind_to_power(v, rho=1.225, R=40, Cp=0.4):
    """风速转功率 (kW)，切出风速限制"""
    A = np.pi * (R ** 2)
    p = 0.5 * rho * A * Cp * (v ** 3)
    p[v < 3] = 0
    p[v > 25] = 0
    return p / 1e3

def load_wind_data(file_path):
    """读取NetCDF风场数据"""
    try:
        ds = nc.Dataset(file_path)
        u_true = ds.variables['UGRD10m'][:, 0, 0]
        v_true = ds.variables['VGRD10m'][:, 0, 0]
        ds.close()
        return u_true, v_true
    except Exception as e:
        print(f"读取NC文件失败: {e}")
        raise

def extended_kalman_filter_polar(u_zs, v_zs, dt=1.0, R_var=10.0, Q_var_s=0.02, Q_var_theta=0.0002):
    """
    扩展卡尔曼滤波器：极坐标状态 [风速, 风速速率, 风向(rad), 风向速率]
    返回：后验估计 u, 先验预测 u, 后验 v, 先验 v
    """
    N = len(u_zs)

    # 初始化状态
    s0 = np.sqrt(u_zs[0]**2 + v_zs[0]**2)
    theta0 = np.arctan2(v_zs[0], u_zs[0])
    x = np.array([[s0, 0.0, theta0, 0.0]]).T

    P = np.diag([1.0, 1.0, 1.0, 1.0])

    # 状态转移矩阵（恒定速率模型）
    F = np.array([
        [1, dt, 0, 0],
        [0, 1,  0, 0],
        [0, 0,  1, dt],
        [0, 0,  0, 1]
    ])

    # 过程噪声协方差（风速和风向分开）
    q_s = Q_discrete_white_noise(dim=2, dt=dt, var=Q_var_s)
    q_theta = Q_discrete_white_noise(dim=2, dt=dt, var=Q_var_theta)
    Q = block_diag(q_s, q_theta)

    # 观测噪声协方差
    R = np.array([[R_var, 0],
                  [0, R_var]])

    estimates_u, priors_u = [], []
    estimates_v, priors_v = [], []

    for u_z, v_z in zip(u_zs, v_zs):
        # 预测步
        x = F @ x
        P = F @ P @ F.T + Q

        S_prior, theta_prior = x[0, 0], x[2, 0]
        priors_u.append(S_prior * np.cos(theta_prior))
        priors_v.append(S_prior * np.sin(theta_prior))

        # 更新步
        S_k, theta_k = x[0, 0], x[2, 0]

        # 非线性观测函数
        hx = np.array([[S_k * np.cos(theta_k)],
                       [S_k * np.sin(theta_k)]])
        # 雅可比矩阵
        H = np.array([
            [np.cos(theta_k), 0, -S_k * np.sin(theta_k), 0],
            [np.sin(theta_k), 0,  S_k * np.cos(theta_k), 0]
        ])

        S_mat = H @ P @ H.T + R
        K = P @ H.T @ inv(S_mat)

        z = np.array([[u_z], [v_z]])
        y = z - hx
        x = x + K @ y

        # 角度归一化至 [-pi, pi]
        x[2, 0] = (x[2, 0] + np.pi) % (2 * np.pi) - np.pi

        P = (np.eye(4) - K @ H) @ P

        S_post, theta_post = x[0, 0], x[2, 0]
        estimates_u.append(S_post * np.cos(theta_post))
        estimates_v.append(S_post * np.sin(theta_post))

    return (np.array(estimates_u), np.array(priors_u),
            np.array(estimates_v), np.array(priors_v))

def calculate_wind_direction(u, v):
    """计算风向 0~360°"""
    return np.mod(np.degrees(np.arctan2(v, u)), 360)

def calculate_direction_maae(true_dir, current_dir):
    """风向平均绝对角度误差"""
    diff = (current_dir - true_dir + 180) % 360 - 180
    return np.mean(np.abs(diff))

# =====================================================
# 1. 数据加载（全局共用）
# =====================================================
u_true, v_true = load_wind_data('DL20260323000121.nc')
N = len(u_true)
speed_true = np.sqrt(u_true**2 + v_true**2)
dir_true = calculate_wind_direction(u_true, v_true)
power_true = wind_to_power(speed_true)

print(f"数据加载成功，共 {N} 个时间步")

# =====================================================
# 第一部分：滤波改善实验（后验 vs 噪声）
# σ = 1.2，蒙特卡洛 50 次
# =====================================================
mc_runs_filt = 50
noise_sigma_filt = 1.3
imp_s_list, imp_p_list, imp_dir_list = [], [], []

print(f"\n【实验1】滤波改善实验（σ={noise_sigma_filt}，MC={mc_runs_filt}）开始...")

for i in range(mc_runs_filt):
    np.random.seed(i)
    u_noisy = u_true + np.random.normal(0, noise_sigma_filt, N)
    v_noisy = v_true + np.random.normal(0, noise_sigma_filt, N)

    # EKF 滤波（同时获得后验和先验）
    u_filt, u_prior, v_filt, v_prior = extended_kalman_filter_polar(
        u_noisy, v_noisy, R_var=10.0, Q_var_s=0.02, Q_var_theta=0.0002
    )

    # 风速
    speed_noisy = np.sqrt(u_noisy**2 + v_noisy**2)
    speed_filt = np.sqrt(u_filt**2 + v_filt**2)
    rmse_s_noisy = calculate_rmse(speed_true, speed_noisy)
    rmse_s_filt = calculate_rmse(speed_true, speed_filt)
    imp_s_list.append((rmse_s_noisy - rmse_s_filt) / rmse_s_noisy * 100)

    # 功率
    power_noisy = wind_to_power(speed_noisy)
    power_filt = wind_to_power(speed_filt)
    rmse_p_noisy = calculate_rmse(power_true, power_noisy)
    rmse_p_filt = calculate_rmse(power_true, power_filt)
    imp_p_list.append((rmse_p_noisy - rmse_p_filt) / rmse_p_noisy * 100)

    # 风向
    dir_noisy = calculate_wind_direction(u_noisy, v_noisy)
    dir_filt = calculate_wind_direction(u_filt, v_filt)
    maae_noisy = calculate_direction_maae(dir_true, dir_noisy)
    maae_filt = calculate_direction_maae(dir_true, dir_filt)
    imp_dir_list.append((maae_noisy - maae_filt) / maae_noisy * 100)

    # 保存最后一次实验用于时间序列绘制
    if i == mc_runs_filt - 1:
        speed_prior = np.sqrt(u_prior**2 + v_prior**2)
        final_filt = {
            'u_noisy': u_noisy, 'v_noisy': v_noisy,
            'u_filt': u_filt, 'v_filt': v_filt,
            'u_prior': u_prior, 'v_prior': v_prior,
            'speed_noisy': speed_noisy, 'speed_filt': speed_filt,
            'speed_prior': speed_prior,
            'power_noisy': power_noisy, 'power_filt': power_filt,
            'dir_noisy': dir_noisy, 'dir_filt': dir_filt,
            'metrics': (rmse_s_noisy, calculate_rmse(speed_true, speed_prior),
                        rmse_s_filt, rmse_p_noisy, rmse_p_filt,
                        maae_noisy, maae_filt)
        }

print("实验1完成。")
print(f"风速 RMSE 改善: {np.mean(imp_s_list):.2f}% ± {np.std(imp_s_list):.2f}%")
print(f"功率 RMSE 改善: {np.mean(imp_p_list):.2f}% ± {np.std(imp_p_list):.2f}%")
print(f"风向 MAAE 改善: {np.mean(imp_dir_list):.2f}% ± {np.std(imp_dir_list):.2f}%")

# --- 图1：改善比例箱线图 ---
fig1, ax1 = plt.subplots(figsize=(8, 6))
bp = ax1.boxplot([imp_s_list, imp_p_list, imp_dir_list], patch_artist=True, widths=0.6)
colors = ['#ADD8E6', '#FFB6C1', '#98FB98']
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

# 设置箱线图样式
for whisker in bp['whiskers']:
    whisker.set(color='gray', linewidth=1.5)
for cap in bp['caps']:
    cap.set(color='gray', linewidth=1.5)
for median in bp['medians']:
    median.set(color='red', linewidth=2)

# 手动设置x轴刻度和标签（解决乱码的关键步骤）
labels = ['风速 (RMSE)', '功率 (RMSE)', '风向 (MAAE)']
ax1.set_xticks([1, 2, 3])
ax1.set_xticklabels(labels, fontsize=12)
ax1.set_title(f"滤波后验改善比例 ({mc_runs_filt} 次蒙特卡洛)", fontsize=14, fontweight='bold')
ax1.set_ylabel("改善百分比 (%)", fontsize=12)
ax1.yaxis.grid(True, linestyle='--', alpha=0.7)
ax1.set_xlim(0.5, 3.5)

plt.tight_layout()
fig1.savefig(os.path.join(output_dir, "图1EKF improvement_boxplot.png"), dpi=300, bbox_inches='tight')
plt.show()

# --- 图2：最后一次实验详细时间序列 ---
d = final_filt
m = d['metrics']

# 图2a: U Component
fig2a = plt.figure(figsize=(12, 4))
plt.plot(d['u_noisy'], 'b.', alpha=0.2, label='Noisy')
plt.plot(u_true, 'k.', alpha=0.6, label='True')
plt.plot(d['u_prior'], 'g--', alpha=0.6, label='1-Step Prior')
plt.plot(d['u_filt'], 'r-', label='Filtered')
plt.title("U Component (Final Run)")
plt.xlabel("Time Step"); plt.ylabel("U (m/s)")
plt.legend(loc='upper right'); plt.grid(True, alpha=0.3)
plt.tight_layout()
fig2a.savefig(os.path.join(output_dir, "图2aEKF u_component_final.png"), dpi=300, bbox_inches='tight')
plt.show()

# 图2b: V Component
fig2b = plt.figure(figsize=(12, 4))
plt.plot(d['v_noisy'], 'b.', alpha=0.2, label='Noisy')
plt.plot(v_true, 'k.', alpha=0.6, label='True')
plt.plot(d['v_prior'], 'g--', alpha=0.6, label='1-Step Prior')
plt.plot(d['v_filt'], 'r-', label='Filtered')
plt.title("V Component (Final Run)")
plt.xlabel("Time Step"); plt.ylabel("V (m/s)")
plt.legend(loc='upper right'); plt.grid(True, alpha=0.3)
plt.tight_layout()
fig2b.savefig(os.path.join(output_dir, "图2bEKF v_component_final.png"), dpi=300, bbox_inches='tight')
plt.show()

# 图2c: Wind Speed
fig2c = plt.figure(figsize=(12, 4))
plt.plot(d['speed_noisy'], 'b.', alpha=0.3, label=f"Noisy (RMSE: {m[0]:.2f})")
plt.plot(speed_true, 'k.', markersize=5, alpha=0.7, label='True')
plt.plot(d['speed_prior'], 'g--', alpha=0.6, label=f"1-Step Prior (RMSE: {m[1]:.2f})")
plt.plot(d['speed_filt'], 'r-', linewidth=2, label=f"Filtered (RMSE: {m[2]:.2f})")
plt.title("Wind Speed Accuracy (Final Run)")
plt.xlabel("Time Step"); plt.ylabel("Wind Speed (m/s)")
plt.legend(loc='upper right'); plt.grid(True, alpha=0.3)
plt.tight_layout()
fig2c.savefig(os.path.join(output_dir, "图2cEKF wind_speed_final.png"), dpi=300, bbox_inches='tight')
plt.show()

# 图2d: Power
fig2d = plt.figure(figsize=(12, 4))
plt.fill_between(range(N), d['power_noisy'], color='blue', alpha=0.1, label='Noisy Power')
plt.plot(power_true, 'k--', alpha=0.8, label='True Power')
plt.plot(d['power_filt'], 'r-', linewidth=2.5, label='Filtered Power')
plt.title("Power Generation Stability (Final Run)")
plt.xlabel("Time Step"); plt.ylabel("Power (kW)")
plt.legend(loc='upper right'); plt.grid(True, alpha=0.2)
plt.tight_layout()
fig2d.savefig(os.path.join(output_dir, "图2dEKF power_final.png"), dpi=300, bbox_inches='tight')
plt.show()

# 图2e: Direction
fig2e = plt.figure(figsize=(12, 4))
plt.plot(d['dir_noisy'], 'b.', alpha=0.3, label=f"Noisy (MAAE: {m[5]:.1f}°)")
plt.plot(dir_true, 'k.', markersize=5, alpha=0.7, label='True')
plt.plot(d['dir_filt'], 'r-', linewidth=2, label=f"Filtered (MAAE: {m[6]:.1f}°)")
plt.title("Wind Direction Tracking (Final Run)")
plt.xlabel("Time Step"); plt.ylabel("Angle (Degrees)")
plt.yticks(np.arange(0, 361, 90))
plt.legend(loc='upper right'); plt.grid(True, alpha=0.2)
plt.tight_layout()
fig2e.savefig(os.path.join(output_dir, "图2eEKF direction_final.png"), dpi=300, bbox_inches='tight')
plt.show()
# ==================== 导出图2各线数据到Excel ====================
time_steps = np.arange(N)
excel_path2 = os.path.join(output_dir, "图2数据_各线条.xlsx")
with pd.ExcelWriter(excel_path2) as writer:
    # --- 图2a: U Component ---
    pd.DataFrame({
        'time': time_steps,
        'u_noisy': final_filt['u_noisy'],
        'u_true': u_true,
        'u_prior': final_filt['u_prior'],
        'u_filt': final_filt['u_filt']
    }).to_excel(writer, sheet_name='U分量', index=False)

    # --- 图2b: V Component ---
    pd.DataFrame({
        'time': time_steps,
        'v_noisy': final_filt['v_noisy'],
        'v_true': v_true,
        'v_prior': final_filt['v_prior'],
        'v_filt': final_filt['v_filt']
    }).to_excel(writer, sheet_name='V分量', index=False)

    # --- 图2c: Wind Speed ---
    pd.DataFrame({
        'time': time_steps,
        'speed_noisy': final_filt['speed_noisy'],
        'speed_true': speed_true,
        'speed_prior': final_filt['speed_prior'],
        'speed_filt': final_filt['speed_filt']
    }).to_excel(writer, sheet_name='风速', index=False)

    # --- 图2d: Power ---
    pd.DataFrame({
        'time': time_steps,
        'power_noisy': final_filt['power_noisy'],
        'power_true': power_true,
        'power_filt': final_filt['power_filt']
    }).to_excel(writer, sheet_name='功率', index=False)

    # --- 图2e: Direction ---
    pd.DataFrame({
        'time': time_steps,
        'dir_noisy': final_filt['dir_noisy'],
        'dir_true': dir_true,
        'dir_filt': final_filt['dir_filt']
    }).to_excel(writer, sheet_name='风向', index=False)

print(f"图2所有线条数据已导出至: {excel_path2}")
# =====================================================
# 第二部分：预报技巧评分（EKF 一步预测 vs 持续性）
# σ = 2.0，蒙特卡洛 50 次
# =====================================================
mc_runs_skill = 50
noise_sigma_skill = 1.3
ss_list_skill = []

print(f"\n【实验2】预报技巧评分实验（σ={noise_sigma_skill}，MC={mc_runs_skill}）开始...")

for i in range(mc_runs_skill):
    np.random.seed(i)
    u_noisy = u_true + np.random.normal(0, noise_sigma_skill, N)
    v_noisy = v_true + np.random.normal(0, noise_sigma_skill, N)

    # 持续性预报
    u_pers = np.concatenate([[u_noisy[0]], u_noisy[:-1]])
    v_pers = np.concatenate([[v_noisy[0]], v_noisy[:-1]])

    # EKF 一步预测（先验）
    _, u_prior, _, v_prior = extended_kalman_filter_polar(
        u_noisy, v_noisy, R_var=10.0, Q_var_s=0.02, Q_var_theta=0.0002
    )

    speed_pers = np.sqrt(u_pers**2 + v_pers**2)
    speed_prior = np.sqrt(u_prior**2 + v_prior**2)

    rmse_pers = calculate_rmse(speed_true, speed_pers)
    rmse_prior = calculate_rmse(speed_true, speed_prior)
    skill = (1 - rmse_prior / rmse_pers) * 100
    ss_list_skill.append(skill)

    if i == mc_runs_skill - 1:
        final_skill = {
            'true': speed_true,
            'pers': speed_pers,
            'prior': speed_prior,
            'rmse_p': rmse_pers,
            'rmse_kf': rmse_prior
        }

print("实验2完成。")
print(f"平均 Skill Score: {np.mean(ss_list_skill):.2f}% ± {np.std(ss_list_skill):.2f}%")

# --- 图3：Skill Score 箱线图 ---
fig3 = plt.figure(figsize=(6, 5))
plt.boxplot(ss_list_skill, patch_artist=True,
            boxprops=dict(facecolor='gold', alpha=0.6))
plt.axhline(0, color='red', linestyle='--', label='Zero Improvement')
plt.title(f"Forecast Skill Score Distribution (σ = {noise_sigma_skill})")
plt.ylabel("Improvement over Persistence (%)")
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
fig3.savefig(os.path.join(output_dir, "图3EKF skill_score_boxplot.png"), dpi=300, bbox_inches='tight')
plt.show()

# --- 图4：预报示例时间序列 ---
fig4 = plt.figure(figsize=(12, 6))
zoom_s, zoom_e = 0, N
plt.plot(final_skill['true'][zoom_s:zoom_e], 'k-', linewidth=2, label='True')
plt.plot(final_skill['pers'][zoom_s:zoom_e], 'b--', alpha=0.7,
         label=f"Persistence (RMSE: {final_skill['rmse_p']:.2f})")
plt.plot(final_skill['prior'][zoom_s:zoom_e], 'r-^', alpha=0.8, markersize=4,
         label=f"EKF Prior (RMSE: {final_skill['rmse_kf']:.2f})")
plt.title("1‑Step Ahead Forecast Example Segment")
plt.xlabel("Time Step"); plt.ylabel("Wind Speed (m/s)")
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
fig4.savefig(os.path.join(output_dir, "图4EKF forecast_example_segment.png"), dpi=300, bbox_inches='tight')
plt.show()
# ==================== 导出图4预报序列数据 ====================
time_steps = np.arange(N)
df_forecast = pd.DataFrame({
    'time': time_steps,
    'wind_speed_true': final_skill['true'],
    'persistence_forecast': final_skill['pers'],
    'EKF_prior_forecast': final_skill['prior']
})
excel_path4 = os.path.join(output_dir, "图4数据_预报序列.xlsx")
df_forecast.to_excel(excel_path4, index=False)
print(f"图4预报序列数据已导出至: {excel_path4}")
# =====================================================
# 第三部分：噪声敏感性分析
# σ 列表含 蒙特卡洛 20 次
# =====================================================
sigma_list = [0.5, 1.0, 1.3, 2.0, 2.5]
mc_runs_sens = 20
ss_means, ss_stds = [], []

print("\n【实验3】噪声敏感性分析开始...")

for sigma in sigma_list:
    ss_temp = []
    for i in range(mc_runs_sens):
        np.random.seed(i)
        u_noisy = u_true + np.random.normal(0, sigma, N)
        v_noisy = v_true + np.random.normal(0, sigma, N)

        u_pers = np.concatenate([[u_noisy[0]], u_noisy[:-1]])
        v_pers = np.concatenate([[v_noisy[0]], v_noisy[:-1]])

        _, u_prior, _, v_prior = extended_kalman_filter_polar(
            u_noisy, v_noisy, R_var=10.0, Q_var_s=0.02, Q_var_theta=0.0002
        )

        speed_pers = np.sqrt(u_pers**2 + v_pers**2)
        speed_prior = np.sqrt(u_prior**2 + v_prior**2)

        rmse_pers = calculate_rmse(speed_true, speed_pers)
        rmse_prior = calculate_rmse(speed_true, speed_prior)
        ss = (1 - rmse_prior / rmse_pers) * 100
        ss_temp.append(ss)

    ss_means.append(np.mean(ss_temp))
    ss_stds.append(np.std(ss_temp))
    print(f"σ = {sigma:.2f}: Skill Score = {np.mean(ss_temp):.2f}% ± {np.std(ss_temp):.2f}%")

# --- 图5：噪声敏感性曲线 ---
fig5 = plt.figure(figsize=(8, 5))
plt.errorbar(sigma_list, ss_means, yerr=ss_stds, fmt='bo-',
             capsize=5, capthick=1.5, elinewidth=1.5, markersize=8)
plt.axhline(0, color='red', linestyle='--', label='Zero Improvement')
plt.xlabel('Measurement Noise σ (m/s)', fontsize=12)
plt.ylabel('Forecast Skill Score (%)', fontsize=12)
plt.title('EKF Forecast Performance vs. Measurement Noise', fontsize=14)
plt.xticks(sigma_list)
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
fig5.savefig(os.path.join(output_dir, "图5EKF noise_sensitivity.png"), dpi=300, bbox_inches='tight')
plt.show()

print("\n所有实验与图表已完成。")