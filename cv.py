import numpy as np
import matplotlib.pyplot as plt
import netCDF4 as nc
from scipy.linalg import inv
from filterpy.common import Q_discrete_white_noise
import os
import pandas as pd

# 设置中文字体支持（解决中文乱码）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

output_dir = "X:\kailman\jupy-py\pd616\CV"          # 你想要的目录名，可以改成别的
os.makedirs(output_dir, exist_ok=True)

# =====================================================
# 0. 通用函数库（所有实验共用）
# =====================================================
def calculate_rmse(true_val, current_val):
    """计算均方根误差"""
    return np.sqrt(np.mean((true_val - current_val) ** 2))

def wind_to_power(v, rho=1.225, R=40, Cp=0.4):
    """将风速转换为功率（kW）"""
    A = np.pi * (R ** 2)
    p = 0.5 * rho * A * Cp * (v ** 3)
    p[v < 3] = 0
    p[v > 25] = 0
    return p / 1e3

def load_wind_data(file_path):
    """从NetCDF文件加载u、v风分量"""
    try:
        ds = nc.Dataset(file_path)
        u_true = ds.variables['UGRD10m'][:, 0, 0]
        v_true = ds.variables['VGRD10m'][:, 0, 0]
        ds.close()
        return u_true, v_true
    except Exception as e:
        print(f"错误：无法读取NC文件: {e}")
        raise

def kalman_filter_1d(zs, dt=1.0, R_var=1.0, Q_var=0.01):
    """
    一维卡尔曼滤波（恒定速度模型）
    返回：滤波后的后验估计，一步预测先验估计
    """
    x = np.array([[zs[0], 0.0]]).T
    P = np.diag([1, 1])
    F = np.array([[1, dt], [0, 1]])
    H = np.array([[1., 0.]])
    R = np.array([[R_var]])
    Q = Q_discrete_white_noise(dim=2, dt=dt, var=Q_var)

    estimates, priors = [], []
    for z in zs:
        # 预测
        x = F @ x
        priors.append(x[0, 0])
        P = F @ P @ F.T + Q
        # 更新
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ (z - H @ x)
        P = (np.eye(2) - K @ H) @ P
        estimates.append(x[0, 0])

    return np.array(estimates), np.array(priors)

def calculate_wind_direction(u, v):
    """计算风向（0~360度）"""
    return np.mod(np.degrees(np.arctan2(v, u)), 360)

def calculate_direction_maae(true_dir, current_dir):
    """风向平均绝对角度误差（考虑角度循环）"""
    diff = (current_dir - true_dir + 180) % 360 - 180
    return np.mean(np.abs(diff))

# =====================================================
# 1. 数据加载（全局共用）
# =====================================================
u_true, v_true = load_wind_data('DL20260323000121.nc')
N = len(u_true)
speed_true = np.sqrt(u_true**2 + v_true**2)

print("数据加载成功，时间步数：", N)

# =====================================================
# 第一部分：滤波改善实验（原第一段代码）
# 目标：评估卡尔曼后验估计相对于带噪观测的提升
# =====================================================
mc_runs_filt = 50
noise_sigma_filt = 1.3
imp_s_list, imp_p_list, imp_dir_list = [], [], []

print(f"\n开始滤波改善实验（σ={noise_sigma_filt}，蒙特卡洛{mc_runs_filt}次）...")

for i in range(mc_runs_filt):
    np.random.seed(i)
    u_noisy = u_true + np.random.normal(0, noise_sigma_filt, N)
    v_noisy = v_true + np.random.normal(0, noise_sigma_filt, N)

    u_filt, u_prior = kalman_filter_1d(u_noisy, R_var=10.0, Q_var=0.02)
    v_filt, v_prior = kalman_filter_1d(v_noisy, R_var=10.0, Q_var=0.02)

    # 风速
    speed_noisy = np.sqrt(u_noisy**2 + v_noisy**2)
    speed_filt = np.sqrt(u_filt**2 + v_filt**2)
    rmse_s_noisy = calculate_rmse(speed_true, speed_noisy)
    rmse_s_filt = calculate_rmse(speed_true, speed_filt)
    imp_s_list.append((rmse_s_noisy - rmse_s_filt) / rmse_s_noisy * 100)

    # 功率
    power_true = wind_to_power(speed_true)
    power_noisy = wind_to_power(speed_noisy)
    power_filt = wind_to_power(speed_filt)
    rmse_p_noisy = calculate_rmse(power_true, power_noisy)
    rmse_p_filt = calculate_rmse(power_true, power_filt)
    imp_p_list.append((rmse_p_noisy - rmse_p_filt) / rmse_p_noisy * 100)

    # 风向
    dir_true = calculate_wind_direction(u_true, v_true)
    dir_noisy = calculate_wind_direction(u_noisy, v_noisy)
    dir_filt = calculate_wind_direction(u_filt, v_filt)
    maae_noisy = calculate_direction_maae(dir_true, dir_noisy)
    maae_filt = calculate_direction_maae(dir_true, dir_filt)
    imp_dir_list.append((maae_noisy - maae_filt) / maae_noisy * 100)

    # 保存最后一次实验数据，用于详细绘图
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

print("滤波改善实验完成。")
print(f"风速RMSE改善:   {np.mean(imp_s_list):.2f}% ± {np.std(imp_s_list):.2f}%")
print(f"功率RMSE改善:   {np.mean(imp_p_list):.2f}% ± {np.std(imp_p_list):.2f}%")
print(f"风向MAAE改善:   {np.mean(imp_dir_list):.2f}% ± {np.std(imp_dir_list):.2f}%")

# --- 图1：滤波改善箱线图（彻底解决乱码问题）---
fig1, ax1 = plt.subplots(figsize=(8, 6))
box_data = [imp_s_list, imp_p_list, imp_dir_list]
bp = ax1.boxplot(box_data, patch_artist=True, widths=0.6)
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

# 手动设置x轴刻度和标签（这是关键修复）
labels = ['风速 (RMSE)', '功率 (RMSE)', '风向 (MAAE)']
ax1.set_xticks([1, 2, 3])
ax1.set_xticklabels(labels, fontsize=12)
ax1.set_title(f"滤波后验改善比例 ({mc_runs_filt}次蒙特卡洛)", fontsize=14, fontweight='bold')
ax1.set_ylabel("改善百分比 (%)", fontsize=12)
ax1.yaxis.grid(True, linestyle='--', alpha=0.7)
ax1.set_xlim(0.5, 3.5)

plt.tight_layout()
fig1.savefig(os.path.join(output_dir, "图1CV improvement_boxplot.png"), dpi=300, bbox_inches='tight')
plt.show()

# --- 图2：最后一次实验的详细时间序列 ---
# ============ 分开的图2：每个变量单独一张图 ============
d = final_filt
m = d['metrics']

# --- 图2a: U Component ---
fig2a = plt.figure(figsize=(12, 4))
plt.plot(d['u_noisy'], 'b.', alpha=0.2, label='Noisy')
plt.plot(u_true, 'k.', alpha=0.6, label='True')
plt.plot(d['u_prior'], 'g--', alpha=0.6, label='1-Step Prior')
plt.plot(d['u_filt'], 'r-', label='Filtered')
plt.title("U Component (Final Run)")
plt.xlabel("Time Step")
plt.ylabel("U (m/s)")
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
fig2a.savefig(os.path.join(output_dir, "图2aCV u_component_final.png"), dpi=300, bbox_inches='tight')
plt.show()

# --- 图2b: V Component ---
fig2b = plt.figure(figsize=(12, 4))
plt.plot(d['v_noisy'], 'b.', alpha=0.2, label='Noisy')
plt.plot(v_true, 'k.', alpha=0.6, label='True')
plt.plot(d['v_prior'], 'g--', alpha=0.6, label='1-Step Prior')
plt.plot(d['v_filt'], 'r-', label='Filtered')
plt.title("V Component (Final Run)")
plt.xlabel("Time Step")
plt.ylabel("V (m/s)")
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
fig2b.savefig(os.path.join(output_dir, "图2bCV v_component_final.png"), dpi=300, bbox_inches='tight')
plt.show()

# --- 图2c: Wind Speed ---
fig2c = plt.figure(figsize=(12, 4))
plt.plot(d['speed_noisy'], 'b.', alpha=0.3, label=f"Noisy (RMSE: {m[0]:.2f})")
plt.plot(speed_true, 'k.', markersize=5, alpha=0.7, label='True')
plt.plot(d['speed_prior'], 'g--', alpha=0.6, label=f"1-Step Prior (RMSE: {m[1]:.2f})")
plt.plot(d['speed_filt'], 'r-', linewidth=2, label=f"Filtered (RMSE: {m[2]:.2f})")
plt.title("Wind Speed Accuracy (Final Run)")
plt.xlabel("Time Step")
plt.ylabel("Wind Speed (m/s)")
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
fig2c.savefig(os.path.join(output_dir, "图2cCV wind_speed_final.png"), dpi=300, bbox_inches='tight')
plt.show()

# --- 图2d: Power ---
fig2d = plt.figure(figsize=(12, 4))
plt.fill_between(range(N), d['power_noisy'], color='blue', alpha=0.1, label='Noisy Power')
plt.plot(power_true, 'k--', alpha=0.8, label='True Power')
plt.plot(d['power_filt'], 'r-', linewidth=2.5, label='Filtered Power')
plt.title("Power Generation Stability (Final Run)")
plt.xlabel("Time Step")
plt.ylabel("Power (kW)")
plt.legend(loc='upper right')
plt.grid(True, alpha=0.2)
plt.tight_layout()
fig2d.savefig(os.path.join(output_dir, "图2dCV power_final.png"), dpi=300, bbox_inches='tight')
plt.show()

# --- 图2e: Direction ---
fig2e = plt.figure(figsize=(12, 4))
plt.plot(d['dir_noisy'], 'b.', alpha=0.3, label=f"Noisy (MAAE: {m[5]:.1f}°)")
plt.plot(dir_true, 'k.', markersize=5, alpha=0.7, label='True')
plt.plot(d['dir_filt'], 'r-', linewidth=2, label=f"Filtered (MAAE: {m[6]:.1f}°)")
plt.title("Wind Direction Tracking (Final Run)")
plt.xlabel("Time Step")
plt.ylabel("Angle (Degrees)")
plt.yticks(np.arange(0, 361, 90))
plt.legend(loc='upper right')
plt.grid(True, alpha=0.2)
plt.tight_layout()
fig2e.savefig(os.path.join(output_dir, "图2eCV direction_final.png"), dpi=300, bbox_inches='tight')
plt.show()

# ==================== 导出图2各线数据到Excel ====================
# 创建时间轴
time_steps = np.arange(N)

excel_path = os.path.join(output_dir, "图2数据_各线条.xlsx")
with pd.ExcelWriter(excel_path) as writer:
    # --- 图2a: U Component ---
    df_u = pd.DataFrame({
        'time': time_steps,
        'u_noisy': final_filt['u_noisy'],
        'u_true': u_true,
        'u_prior': final_filt['u_prior'],
        'u_filt': final_filt['u_filt']
    })
    df_u.to_excel(writer, sheet_name='U分量', index=False)

    # --- 图2b: V Component ---
    df_v = pd.DataFrame({
        'time': time_steps,
        'v_noisy': final_filt['v_noisy'],
        'v_true': v_true,
        'v_prior': final_filt['v_prior'],
        'v_filt': final_filt['v_filt']
    })
    df_v.to_excel(writer, sheet_name='V分量', index=False)

    # --- 图2c: Wind Speed ---
    df_speed = pd.DataFrame({
        'time': time_steps,
        'speed_noisy': final_filt['speed_noisy'],
        'speed_true': speed_true,
        'speed_prior': final_filt['speed_prior'],
        'speed_filt': final_filt['speed_filt']
    })
    df_speed.to_excel(writer, sheet_name='风速', index=False)

    # --- 图2d: Power ---
    df_power = pd.DataFrame({
        'time': time_steps,
        'power_noisy': final_filt['power_noisy'],
        'power_true': power_true,
        'power_filt': final_filt['power_filt']
    })
    df_power.to_excel(writer, sheet_name='功率', index=False)

    # --- 图2e: Direction ---
    df_dir = pd.DataFrame({
        'time': time_steps,
        'dir_noisy': final_filt['dir_noisy'],
        'dir_true': dir_true,
        'dir_filt': final_filt['dir_filt']
    })
    df_dir.to_excel(writer, sheet_name='风向', index=False)

print(f"图2所有线条数据已导出至: {excel_path}")

# =====================================================
# 第二部分：预报技巧评分（KF一步预测 vs 持续性预报）
# =====================================================
mc_runs_skill = 50
noise_sigma_skill = 1.3
ss_list_skill = []

print(f"\n开始预报技巧评分实验（σ={noise_sigma_skill}，蒙特卡洛{mc_runs_skill}次）...")

for i in range(mc_runs_skill):
    np.random.seed(i)
    u_noisy = u_true + np.random.normal(0, noise_sigma_skill, N)
    v_noisy = v_true + np.random.normal(0, noise_sigma_skill, N)

    # 持续性预报（上一时刻观测）
    u_pers = np.concatenate([[u_noisy[0]], u_noisy[:-1]])
    v_pers = np.concatenate([[v_noisy[0]], v_noisy[:-1]])

    # 卡尔曼一步预测
    _, u_prior = kalman_filter_1d(u_noisy, R_var=10.0, Q_var=0.02)
    _, v_prior = kalman_filter_1d(v_noisy, R_var=10.0, Q_var=0.02)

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

print("预报技巧评分实验完成。")
print(f"平均Skill Score: {np.mean(ss_list_skill):.2f}% ± {np.std(ss_list_skill):.2f}%")

# --- 图3：Skill Score箱线图 ---
fig3 = plt.figure(figsize=(6, 5))
plt.boxplot(ss_list_skill, patch_artist=True,
            boxprops=dict(facecolor='gold', alpha=0.6))
plt.axhline(0, color='red', linestyle='--', label='Zero Improvement')
plt.title(f"Forecast Skill Score (σ = {noise_sigma_skill})")
plt.ylabel("Improvement over Persistence (%)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
fig3.savefig(os.path.join(output_dir, "图3CV skill_score_boxplot.png"), dpi=300, bbox_inches='tight')
plt.show()

# --- 图4：示例预报时间序列 ---
print("数据长度 N =", N)

fig4 = plt.figure(figsize=(12, 6))
zoom_s = min(100, max(0, N-100))
zoom_e = min(200, N)
plt.plot(final_skill['true'][zoom_s:zoom_e], 'k-', linewidth=2, label='True')
plt.plot(final_skill['pers'][zoom_s:zoom_e], 'b--', alpha=0.7,
         label=f"Persistence (RMSE: {final_skill['rmse_p']:.2f})")
plt.plot(final_skill['prior'][zoom_s:zoom_e], 'r-^', alpha=0.8, markersize=4,
         label=f"KF Prior (RMSE: {final_skill['rmse_kf']:.2f})")
plt.title("1‑Step Ahead Forecast Example Segment")
plt.xlabel("Time Step")
plt.ylabel("Wind Speed (m/s)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
fig4.savefig(os.path.join(output_dir, "图4CV forecast_example_segment.png"), dpi=300, bbox_inches='tight')
plt.show()

# ==================== 导出图4预报序列数据 ====================
time_steps = np.arange(N)

df_forecast = pd.DataFrame({
    'time': time_steps,
    'wind_speed_true': final_skill['true'],
    'persistence_forecast': final_skill['pers'],
    'KF_prior_forecast': final_skill['prior']
})

excel_path4 = os.path.join(output_dir, "图4数据_预报序列.xlsx")
df_forecast.to_excel(excel_path4, index=False)
print(f"图4预报序列数据已导出至: {excel_path4}")

# =====================================================
# 第三部分：噪声敏感性分析
# =====================================================
sigma_list = [0.5, 1.0, 1.3, 2.0, 2.5]
mc_runs_sens = 20
ss_means, ss_stds = [], []

print("\n开始噪声敏感性分析...")

for sigma in sigma_list:
    ss_temp = []
    for i in range(mc_runs_sens):
        np.random.seed(i)
        u_noisy = u_true + np.random.normal(0, sigma, N)
        v_noisy = v_true + np.random.normal(0, sigma, N)

        u_pers = np.concatenate([[u_noisy[0]], u_noisy[:-1]])
        v_pers = np.concatenate([[v_noisy[0]], v_noisy[:-1]])

        _, u_prior = kalman_filter_1d(u_noisy, R_var=10.0, Q_var=0.02)
        _, v_prior = kalman_filter_1d(v_noisy, R_var=10.0, Q_var=0.02)

        speed_pers = np.sqrt(u_pers**2 + v_pers**2)
        speed_prior = np.sqrt(u_prior**2 + v_prior**2)

        rmse_pers = calculate_rmse(speed_true, speed_pers)
        rmse_prior = calculate_rmse(speed_true, speed_prior)
        ss = (1 - rmse_prior / rmse_pers) * 100
        ss_temp.append(ss)

    ss_means.append(np.mean(ss_temp))
    ss_stds.append(np.std(ss_temp))
    print(f"σ = {sigma:.1f}: Skill Score = {np.mean(ss_temp):.2f}% ± {np.std(ss_temp):.2f}%")

# --- 图5：噪声敏感性曲线 ---
fig5 = plt.figure(figsize=(8, 5))
plt.errorbar(sigma_list, ss_means, yerr=ss_stds, fmt='bo-',
             capsize=5, capthick=1.5, elinewidth=1.5)
plt.axhline(0, color='red', linestyle='--', label='Zero Improvement')
plt.xlabel('Measurement Noise σ (m/s)')
plt.ylabel('Forecast Skill Score (%)')
plt.title('Kalman Forecast Performance vs. Noise Level')
plt.xticks(sigma_list)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
fig5.savefig(os.path.join(output_dir, "图5CV noise_sensitivity.png"), dpi=300, bbox_inches='tight')
plt.show()

print("\n全部分析完成。")