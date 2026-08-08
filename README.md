# Kalman Filter Wind Data Analysis - Code Wiki

## 1. 项目概览

### 1.1 项目简介
本项目是一个**风场数据卡尔曼滤波对比研究平台**，旨在评估三种不同卡尔曼滤波算法在风速、风向、风电功率预测中的性能表现。通过蒙特卡洛模拟方法，系统地对比分析滤波改善效果、预报技巧评分以及噪声敏感性。

### 1.2 项目目标
- 评估不同运动学模型（恒定加速度CA、恒定速度CV）下线性卡尔曼滤波的性能
- 研究极坐标扩展卡尔曼滤波（EKF）处理非线性风场数据的优势
- 量化滤波后验估计相对于带噪观测的改善程度
- 评估卡尔曼一步预测相对于持续性预报（Persistence Forecast）的预报技巧
- 分析测量噪声强度对滤波性能的影响

### 1.3 项目架构

```
x:/kailman/jupy-py/
├── kal/                          # 主项目目录
│   ├── ca.py                     # 恒定加速度(CA)卡尔曼滤波脚本
│   ├── cv.py                     # 恒定速度(CV)卡尔曼滤波脚本
│   ├── ekf.py                    # 扩展卡尔曼滤波(EKF)脚本
│   ├── Untitled17.ipynb          # Jupyter Notebook交互版本
│   └── CodeWiki.md               # 本文档
├── DL20260323000121.nc           # 主实验风场NetCDF数据（共用）
├── DL20260610000391.nc           # 备用风场数据
└── pd616/                        # 输出目录（脚本自动创建）
    ├── CA/                       # CA算法输出结果
    ├── CV/                       # CV算法输出结果
    └── EKF/                      # EKF算法输出结果
```

---

## 2. 主要模块职责

### 2.1 ca.py - 恒定加速度卡尔曼滤波
**路径**: [ca.py](file:///x:/kailman/jupy-py/kal/ca.py)

| 功能域 | 说明 |
|--------|------|
| 运动模型 | 三阶线性模型：`[位置, 速度, 加速度]` |
| 状态转移矩阵 F | 3×3，手动构造完整过程噪声矩阵Q |
| 独立处理 | U和V分量分别独立运行1D卡尔曼滤波 |
| 输出目录 | `X:/kailman/jupy-py/pd616/CA/` |

### 2.2 cv.py - 恒定速度卡尔曼滤波
**路径**: [cv.py](file:///x:/kailman/jupy-py/kal/cv.py)

| 功能域 | 说明 |
|--------|------|
| 运动模型 | 二阶线性模型：`[位置, 速度]` |
| 状态转移矩阵 F | 2×2，使用 filterpy 库的 `Q_discrete_white_noise` 构造过程噪声 |
| 独立处理 | U和V分量分别独立运行1D卡尔曼滤波 |
| 输出目录 | `X:/kailman/jupy-py/pd616/CV/` |

### 2.3 ekf.py - 极坐标扩展卡尔曼滤波
**路径**: [ekf.py](file:///x:/kailman/jupy-py/kal/ekf.py)

| 功能域 | 说明 |
|--------|------|
| 状态空间 | 极坐标四维状态：`[风速 S, 风速速率 dS, 风向 θ, 风向速率 dθ]` |
| 非线性 | 观测函数 h(x) 将极坐标(S,θ)映射到笛卡尔坐标(u,v)，需计算雅可比矩阵H |
| 角度处理 | 每步更新后将θ归一化至 `[-π, π]` 区间 |
| 过程噪声 | 使用 block_diag 拼接风速子块和风向子块的离散白噪声 |
| 输出目录 | `X:/kailman/jupy-py/pd616/EKF/` |

---

## 3. 关键函数详细说明

### 3.1 通用工具函数（三文件共用）

#### `calculate_rmse(true_val, current_val)`
**文件**: [ca.py#L18-L20](file:///x:/kailman/jupy-py/kal/ca.py#L18-L20), [cv.py#L19-L21](file:///x:/kailman/jupy-py/kal/cv.py#L19-L21), [ekf.py#L20-L22](file:///x:/kailman/jupy-py/kal/ekf.py#L20-L22)

**功能**: 计算均方根误差（Root Mean Square Error），用于衡量估计精度。

**参数**:
- `true_val` (np.ndarray): 真实值数组
- `current_val` (np.ndarray): 估计/预测值数组

**返回**: `float` - RMSE标量值

**公式**: 
```
RMSE = sqrt(mean((true - pred)^2))
```

---

#### `wind_to_power(v, rho=1.225, R=40, Cp=0.4)`
**文件**: [ca.py#L22-L28](file:///x:/kailman/jupy-py/kal/ca.py#L22-L28), [cv.py#L23-L29](file:///x:/kailman/jupy-py/kal/cv.py#L23-L29), [ekf.py#L24-L30](file:///x:/kailman/jupy-py/kal/ekf.py#L24-L30)

**功能**: 根据贝茨理论将风速(m/s)转换为风电功率(kW)，包含切入/切出风速限制。

**参数**:
- `v` (np.ndarray): 风速数组 (m/s)
- `rho` (float): 空气密度，默认 1.225 kg/m³
- `R` (float): 风轮半径，默认 40 m
- `Cp` (float): 功率系数，默认 0.4

**返回**: `np.ndarray` - 功率数组 (kW)

**物理模型**:
- 切入风速: v < 3 m/s → 功率 = 0
- 正常工作: 3 ≤ v ≤ 25 m/s → P = 0.5·ρ·A·Cp·v³ / 1000 (kW)
- 切出风速: v > 25 m/s → 功率 = 0

---

#### `load_wind_data(file_path)`
**文件**: [ca.py#L30-L40](file:///x:/kailman/jupy-py/kal/ca.py#L30-L40), [cv.py#L31-L41](file:///x:/kailman/jupy-py/kal/cv.py#L31-L41), [ekf.py#L32-L42](file:///x:/kailman/jupy-py/kal/ekf.py#L32-L42)

**功能**: 从NetCDF格式文件加载10米高度U/V风分量时间序列。

**参数**:
- `file_path` (str): NetCDF文件路径

**返回**: `(u_true, v_true)` - U分量和V分量的1D数组

**数据结构要求**:
- 变量名: `UGRD10m`, `VGRD10m`
- 维度索引: `[:, 0, 0]` 即取所有时间步、第一个网格点

---

#### `calculate_wind_direction(u, v)`
**文件**: [ca.py#L83-L85](file:///x:/kailman/jupy-py/kal/ca.py#L83-L85), [cv.py#L70-L72](file:///x:/kailman/jupy-py/kal/cv.py#L70-L72), [ekf.py#L118-L120](file:///x:/kailman/jupy-py/kal/ekf.py#L118-L120)

**功能**: 将U/V笛卡尔风分量转换为风向角度（0°~360°顺时针）。

**参数**:
- `u` (np.ndarray): 纬向风分量 (向东为正)
- `v` (np.ndarray): 经向风分量 (向北为正)

**返回**: `np.ndarray` - 风向角度数组，范围 [0, 360)

---

#### `calculate_direction_maae(true_dir, current_dir)`
**文件**: [ca.py#L87-L90](file:///x:/kailman/jupy-py/kal/ca.py#L87-L90), [cv.py#L74-L77](file:///x:/kailman/jupy-py/kal/cv.py#L74-L77), [ekf.py#L122-L125](file:///x:/kailman/jupy-py/kal/ekf.py#L122-L125)

**功能**: 计算风向的**平均绝对角度误差**（Mean Absolute Angular Error），考虑360°循环特性。

**关键逻辑**:
```python
diff = (current_dir - true_dir + 180) % 360 - 180  # 将角度差映射到 [-180, 180)
maae = mean(abs(diff))
```

---

### 3.2 核心滤波函数

#### `kalman_filter_1d(zs, dt=1.0, R_var=1.0, Q_var=0.01)` — CA 版本
**文件**: [ca.py#L42-L81](file:///x:/kailman/jupy-py/kal/ca.py#L42-L81)

**功能**: 一维**三阶**（恒定加速度）卡尔曼滤波器。

**状态向量**: `x = [位置, 速度, 加速度]^T`，维度 3×1

**关键矩阵**:
| 矩阵 | 维度 | 构造方式 |
|------|------|----------|
| F (状态转移) | 3×3 | 手动构造：含 dt, 0.5dt² 项 |
| H (观测矩阵) | 1×3 | `[1, 0, 0]`，仅观测位置 |
| R (观测噪声) | 1×1 | `R_var` 标量 |
| Q (过程噪声) | 3×3 | 手动构造离散白噪声矩阵，含 dt⁴/4, dt³/2 等项 |

**参数**:
- `zs` (np.ndarray): 观测序列
- `dt` (float): 时间步长，默认 1.0
- `R_var` (float): 观测噪声方差，默认 1.0
- `Q_var` (float): 过程噪声强度系数，默认 0.01

**返回**: `(estimates, priors)` - 后验估计数组和一步先验预测数组

**标准卡尔曼滤波流程**（每步迭代）:
1. **预测**: `x_prior = F @ x`；`P = F @ P @ F.T + Q`
2. **卡尔曼增益**: `K = P @ H.T @ inv(H @ P @ H.T + R)`
3. **更新**: `x = x_prior + K @ (z - H @ x_prior)`；`P = (I - K @ H) @ P`

---

#### `kalman_filter_1d(zs, dt=1.0, R_var=1.0, Q_var=0.01)` — CV 版本
**文件**: [cv.py#L43-L68](file:///x:/kailman/jupy-py/kal/cv.py#L43-L68)

**功能**: 一维**二阶**（恒定速度）卡尔曼滤波器。

**状态向量**: `x = [位置, 速度]^T`，维度 2×1

**与CA版本的区别**:
| 特性 | CV版本 | CA版本 |
|------|--------|--------|
| 状态维度 | 2 | 3 |
| F矩阵 | `[[1,dt],[0,1]]` | 含加速度项的3×3 |
| Q构造 | 调用 `Q_discrete_white_noise(dim=2, ...)` | 手动矩阵 |
| 状态初始化 | `[z0, 0]` | `[z0, 0, 0]` |
| P初始化 | diag([1,1]) | diag([1,1,1]) |

**依赖**: `filterpy.common.Q_discrete_white_noise`

---

#### `extended_kalman_filter_polar(u_zs, v_zs, dt=1.0, R_var=10.0, Q_var_s=0.02, Q_var_theta=0.0002)`
**文件**: [ekf.py#L44-L116](file:///x:/kailman/jupy-py/kal/ekf.py#L44-L116)

**功能**: 极坐标下的**扩展卡尔曼滤波器**，同时处理U/V观测并保持风速-风向耦合。

**状态向量**: `x = [S, dS, θ, dθ]^T` = `[风速, 风速变化率, 风向(rad), 风向变化率]`

**关键实现细节**:

1. **状态转移矩阵 F (4×4)**:
   ```
   [[1, dt, 0,  0],
    [0, 1,  0,  0],
    [0, 0,  1,  dt],
    [0, 0,  0,  1]]
   ```
   风速和风向各为独立的恒定速度子模型。

2. **过程噪声 Q (4×4)**:
   - 调用 `Q_discrete_white_noise(dim=2, ...)` 分别生成风速子块 q_s 和风向子块 q_theta
   - 通过 `scipy.linalg.block_diag(q_s, q_theta)` 拼接为4×4矩阵
   - 注意：`Q_var_theta` 远小于 `Q_var_s`（0.0002 vs 0.02），符合风向变化更缓慢的物理直觉

3. **非线性观测函数 h(x)**:
   ```
   h_x = [S·cos(θ), S·sin(θ)]^T   # 极坐标 → 笛卡尔(u,v)
   ```

4. **观测雅可比矩阵 H (2×4)**: （每步重算，因依赖当前 S_k 和 θ_k）
   ```
   [[cosθ, 0, -S·sinθ, 0],
    [sinθ, 0,  S·cosθ, 0]]
   ```
   这是EKF区别于线性KF的核心——对非线性h(x)在当前状态处一阶泰勒展开。

5. **角度归一化**（L107）:
   ```python
   x[2, 0] = (x[2, 0] + np.pi) % (2 * np.pi) - np.pi
   ```
   将更新后的风向限制在 [-π, π]，防止角度累积漂移导致滤波器发散。

**参数**:
- `u_zs`, `v_zs` (np.ndarray): U和V方向的观测序列
- `R_var` (float): U/V观测噪声方差
- `Q_var_s` (float): 风速过程噪声强度
- `Q_var_theta` (float): 风向过程噪声强度

**返回**: `(estimates_u, priors_u, estimates_v, priors_v)` - 四数组元组

---

## 4. 三大实验框架（三脚本共用的流水线结构）

每个脚本均按照以下 **3×N 蒙特卡洛实验 → 5张图 + 2个Excel** 的固定流水线执行：

### 4.1 第一部分：滤波改善实验
**代码位置（以ekf为例）**: [ekf.py#L138-L198](file:///x:/kailman/jupy-py/kal/ekf.py#L138-L198)

| 参数项 | 值 |
|--------|----|
| 蒙特卡洛次数 | 50 次（seed 0~49 保证可复现） |
| 噪声水平 σ | 1.3 m/s |
| 加噪方式 | u_noisy = u_true + N(0, σ²)，V分量独立同分布 |

**评估指标**（对三类指标均计算改善百分比）:
```
改善率 = (RMSE_noisy - RMSE_filtered) / RMSE_noisy × 100%
```
- **风速改善**: 基于 RMSE(speed_true, speed_xxx)
- **功率改善**: 基于 RMSE(power_true, power_xxx)
- **风向改善**: 基于 MAAE(dir_true, dir_xxx)

**输出图表**:
- **图1**: 箱线图 - 风速/功率/风向三项改善比例的分布（50次MC样本）
- **图2a~2e**: 最后一次（第50次）蒙特卡洛的时间序列对比图
  - 2a: U分量（Noisy点 / True点 / Prior虚线 / Filtered实线）
  - 2b: V分量（同上）
  - 2c: 合成风速（带RMSE标注）
  - 2d: 风电功率（Noisy填充区 / True虚线 / Filtered粗实线）
  - 2e: 风向角度（带MAAE标注，0°~360°y轴刻度）
- **Excel1**: 图2各子图的所有线条原始数据（分5个sheet：U分量/V分量/风速/功率/风向）

### 4.2 第二部分：预报技巧评分实验
**代码位置（以ekf为例）**: [ekf.py#L344-L386](file:///x:/kailman/jupy-py/kal/ekf.py#L344-L386)

| 参数项 | 值 |
|--------|----|
| 蒙特卡洛次数 | 50 次 |
| 噪声水平 σ | 1.3 m/s |
| 基准预报 | **持续性预报（Persistence）**：即预报值 = 上一时刻观测 |
| 试验预报 | 卡尔曼滤波的**一步先验（Prior）**预测 |

**Skill Score 定义**:
```
Skill Score = (1 - RMSE_KF_prior / RMSE_Persistence) × 100%
```
- > 0%：KF优于持续性预报
- = 0%：两者相当
- < 0%：KF差于持续性预报（罕见）

**输出图表**:
- **图3**: Skill Score 箱线图（50次MC，红线=零改善基准）
- **图4**: 示例时间序列（仅绘制最后一次MC，展示True/Persistence/KF Prior三者对比）
- **Excel2**: 图4的完整预报序列数据（三列：true/persistence/KF或EKF prior）

### 4.3 第三部分：噪声敏感性分析
**代码位置（以ekf为例）**: [ekf.py#L425-L459](file:///x:/kailman/jupy-py/kal/ekf.py#L425-L459)

| 参数项 | 值 |
|--------|----|
| σ 扫描序列 | [0.5, 1.0, 1.3, 2.0, 2.5] m/s |
| 每σ的MC次数 | 20 次 |
| 评估指标 | 同第二部分的 Skill Score |

**输出图表**:
- **图5**: 噪声敏感性误差棒曲线（横轴σ，纵轴Skill Score，误差线=±1std），红色虚线为零改善基准

---

## 5. 依赖关系

### 5.1 外部依赖库
| 库名 | 用途 | 导入位置 |
|------|------|----------|
| `numpy` | 数值计算、数组操作、矩阵运算、随机数 | 所有文件L1 |
| `matplotlib.pyplot` | 图表绘制（箱线图、时间序列、误差棒） | 所有文件L2 |
| `netCDF4` | 读取NetCDF格式风场数据 | 所有文件L3 |
| `scipy.linalg` | 矩阵求逆(`inv`)、块对角拼接(`block_diag`，仅ekf) | ca/cv L4, ekf L4 |
| `filterpy.common` | `Q_discrete_white_noise` 离散白噪声构造（仅cv/ekf） | cv L5, ekf L5 |
| `os` | 目录创建、路径拼接 | 所有文件L6 |
| `pandas` | DataFrame构造、写入多Sheet Excel文件 | 所有文件L7 |

### 5.2 依赖对比矩阵
| 依赖项 | ca.py | cv.py | ekf.py |
|--------|:-----:|:-----:|:------:|
| numpy | ✔ | ✔ | ✔ |
| matplotlib | ✔ | ✔ | ✔ |
| netCDF4 | ✔ | ✔ | ✔ |
| scipy.linalg.inv | ✔（未使用） | ✔（未使用） | ✔（使用） |
| scipy.linalg.block_diag | ✘ | ✘ | ✔ |
| filterpy.Q_discrete_white_noise | ✘（手动构造Q） | ✔ | ✔ |
| pandas | ✔ | ✔ | ✔ |
| os | ✔ | ✔ | ✔ |

### 5.3 内部数据依赖
```
DL20260323000121.nc (风场观测真值)
        │
        ├─→ load_wind_data()
        │       │
        │       ├─→ u_true, v_true (N,)
        │       ├─→ speed_true = sqrt(u²+v²)
        │       ├─→ dir_true = atan2(v,u)
        │       └─→ power_true = wind_to_power(speed_true)
        │
        └─→ 三大实验（加噪 → 滤波 → 指标计算 → 绘图/导出Excel）
```

---

## 6. 项目运行方式

### 6.1 环境准备

#### 安装依赖
```bash
pip install numpy matplotlib netCDF4 scipy filterpy pandas openpyxl
```
> 注：`openpyxl` 为 pandas 写入 .xlsx 的引擎，未显式导入但必需。

#### 数据文件准备
确保 NetCDF 数据文件位于**脚本运行的工作目录**或脚本中指定的路径：
```
DL20260323000121.nc    # 必需（硬编码在三个文件的 load_wind_data 调用中）
```

### 6.2 运行脚本

#### 方式一：直接运行 Python 脚本（推荐）
```bash
# 1. 运行恒定加速度卡尔曼滤波
cd x:/kailman/jupy-py/kal
python ca.py

# 2. 运行恒定速度卡尔曼滤波
python cv.py

# 3. 运行扩展卡尔曼滤波
python ekf.py
```

#### 方式二：使用 Jupyter Notebook
打开 [Untitled17.ipynb](file:///x:/kailman/jupy-py/kal/Untitled17.ipynb) 并按顺序执行单元格。

### 6.3 运行时输出示例（控制台）
```
数据加载成功，共 N 个时间步

【实验1】滤波改善实验（σ=1.3，MC=50）开始...
实验1完成。
风速 RMSE 改善: xx.xx% ± yy.yy%
功率 RMSE 改善: xx.xx% ± yy.yy%
风向 MAAE 改善: xx.xx% ± yy.yy%
图2所有线条数据已导出至: X:/kailman/jupy-py/pd616/XXX/图2数据_各线条.xlsx

【实验2】预报技巧评分实验（σ=1.3，MC=50）开始...
实验2完成。
平均 Skill Score: xx.xx% ± yy.yy%
图4预报序列数据已导出至: X:/kailman/jupy-py/pd616/XXX/图4数据_预报序列.xlsx

【实验3】噪声敏感性分析开始...
σ = 0.50: Skill Score = xx.xx% ± yy.yy%
σ = 1.00: Skill Score = xx.xx% ± yy.yy%
...
σ = 2.50: Skill Score = xx.xx% ± yy.yy%

所有实验与图表已完成。
```

### 6.4 输出文件清单（每种算法独立目录）

**输出根目录**: `X:/kailman/jupy-py/pd616/{CA|CV|EKF}/`

| 文件名 | 类型 | 说明 |
|--------|------|------|
| 图1{CA\|CV\|EKF} improvement_boxplot.png | 图像 | 滤波改善三项指标箱线图 |
| 图2a{·} u_component_final.png | 图像 | U分量时间序列 |
| 图2b{·} v_component_final.png | 图像 | V分量时间序列 |
| 图2c{·} wind_speed_final.png | 图像 | 风速时间序列（带RMSE） |
| 图2d{·} power_final.png | 图像 | 功率时间序列 |
| 图2e{·} direction_final.png | 图像 | 风向时间序列（带MAAE） |
| 图3{·} skill_score_boxplot.png | 图像 | 预报技巧评分箱线图 |
| 图4{·} forecast_example_segment.png | 图像 | 持续性 vs KF预报对比 |
| 图5{·} noise_sensitivity.png | 图像 | 噪声敏感性误差棒曲线 |
| 图2数据_各线条.xlsx | Excel | 5个Sheet：U分量 / V分量 / 风速 / 功率 / 风向 |
| 图4数据_预报序列.xlsx | Excel | 预报序列：true / persistence / KF(或EKF)_prior |

> 每个脚本运行将自动创建对应输出目录（`exist_ok=True`），并覆盖同名文件。

### 6.5 关键可调参数

| 参数名 | 位置 | 默认值 | 含义 |
|--------|------|--------|------|
| `output_dir` | 各文件顶部 | `X:/kailman/jupy-py/pd616/{CA\|CV\|EKF}` | 输出目录 |
| `noise_sigma_filt` | 实验1代码段 | 1.3 m/s | 滤波实验噪声水平 |
| `mc_runs_filt` | 实验1代码段 | 50 | 滤波实验蒙特卡洛次数 |
| `noise_sigma_skill` | 实验2代码段 | 1.3 m/s | 预报实验噪声水平 |
| `mc_runs_skill` | 实验2代码段 | 50 | 预报实验蒙特卡洛次数 |
| `sigma_list` | 实验3代码段 | [0.5,1.0,1.3,2.0,2.5] | 敏感性分析噪声扫描列表 |
| `mc_runs_sens` | 实验3代码段 | 20 | 敏感性分析每σ的MC次数 |
| `R_var` | kalman_filter调用处 | 10.0 | 观测噪声协方差 |
| `Q_var` | CA/CV kalman调用处 | 0.02 | 过程噪声强度 |
| `Q_var_s`, `Q_var_theta` | ekf调用处 | 0.02, 0.0002 | EKF风速/风向过程噪声强度 |

---

## 7. 三种算法的核心差异对比

| 维度 | ca.py (CA-KF) | cv.py (CV-KF) | ekf.py (EKF-Polar) |
|------|:-------------:|:-------------:|:------------------:|
| 状态空间 | 笛卡尔，3阶×2分量 | 笛卡尔，2阶×2分量 | 极坐标，4阶耦合 |
| 状态向量 | [p,v,a] × (U,V独立) | [p,v] × (U,V独立) | [S,dS,θ,dθ] 联合 |
| 滤波器类型 | 线性 KF | 线性 KF | 扩展 KF (EKF) |
| 观测函数 H | 线性 [1,0,0] | 线性 [1,0] | 非线性，需雅可比 |
| 过程噪声Q | 手动构造 3×3 | filterpy 构造 2×2 | block_diag 拼接 4×4 |
| U/V关系 | 完全独立滤波 | 完全独立滤波 | 联合估计，风速-风向耦合 |
| 角度处理 | 间接（滤波后合成） | 间接（滤波后合成） | 直接状态量，每步归一化 |
| 预报物理直觉 | 加速度也恒定（高阶平滑） | 速度恒定（低阶平滑） | 风速、风向各自恒定速率 |

---

## 8. 注意事项与设计要点

### 8.1 中文字体配置
三个脚本顶部均设置了 matplotlib 中文字体支持：
```python
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
```
同时图1的x轴标签采用了**显式 `set_xticks` + `set_xticklabels`** 两步法，这是解决部分系统环境下中文乱码的**关键修复**（见代码注释）。

### 8.2 蒙特卡洛可复现性
所有 for 循环内部均设置 `np.random.seed(i)`，保证同一算法在同一台机器上的结果完全一致，便于跨算法对比。

### 8.3 观测噪声协方差 R_var=10.0 与 σ 的关系
代码中加噪 σ=1.3（方差≈1.69），但 `R_var` 设为 10.0（约5.9倍）。这是一种**保守的调参策略**：故意让滤波器"不信任"观测，从而更多依赖模型预测，在高噪声场景下更鲁棒。可视为一种实用工程调优，而非严格贝叶斯一致。

### 8.4 功率计算的非线性放大效应
`wind_to_power` 为 v³ 关系，因此风速上的小幅RMSE改善会在功率RMSE上被显著放大。三脚本均独立评估功率改善率的原因在此——这是面向风电应用场景的关键业务指标。

### 8.5 EKF的角度归一化（最容易出错的点）
[ekf.py#L107](file:///x:/kailman/jupy-py/kal/ekf.py#L107) 的角度归一化是 EKF 能否稳定收敛的关键。若缺失此步，θ 更新后可能累积超过 2π 范围，导致雅可比矩阵符号错误、滤波器在跨越 0°/360° 边界时发散。

---

## 9. 文件索引速查表

| 主题 | 参考文件与行号 |
|------|----------------|
| 三阶KF（CA）核心实现 | [ca.py#L42-L81](file:///x:/kailman/jupy-py/kal/ca.py#L42-L81) |
| 二阶KF（CV）核心实现 | [cv.py#L43-L68](file:///x:/kailman/jupy-py/kal/cv.py#L43-L68) |
| EKF极坐标滤波核心实现 | [ekf.py#L44-L116](file:///x:/kailman/jupy-py/kal/ekf.py#L44-L116) |
| EKF雅可比矩阵推导 | [ekf.py#L93-L97](file:///x:/kailman/jupy-py/kal/ekf.py#L93-L97) |
| EKF角度归一化 | [ekf.py#L107](file:///x:/kailman/jupy-py/kal/ekf.py#L107) |
| 风速→功率转换公式 | [ca.py#L22-L28](file:///x:/kailman/jupy-py/kal/ca.py#L22-L28) |
| 风向MAAE循环误差处理 | [ca.py#L87-L90](file:///x:/kailman/jupy-py/kal/ca.py#L87-L90) |
| 三大实验流水线结构 | [ekf.py#L127-L473](file:///x:/kailman/jupy-py/kal/ekf.py#L127-L473) |
| 图2数据Excel导出结构 | [ca.py#L258-L310](file:///x:/kailman/jupy-py/kal/ca.py#L258-L310) |
| 噪声敏感性分析循环 | [ekf.py#L425-L459](file:///x:/kailman/jupy-py/kal/ekf.py#L425-L459) |
