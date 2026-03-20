import argparse
import pandas as pd
import numpy as np
from scipy.integrate import odeint,trapezoid,solve_ivp
from scipy.interpolate import interp1d 
import matplotlib.pyplot as plt
from typing import Callable
# ---------------------------
# 固定模型参数 
# ---------------------------

# def extract_key_indices(cp_values, sample_every=4):
#     """
#     给定浓度数组，返回关键点（极值点、首末点、等间隔点）的索引集合（排序后list）
#     """
#     # 一阶差分
#     delta = np.diff(cp_values)
#     sign_delta = np.sign(delta)
#     sign_change = np.diff(sign_delta)

#     # 极大值索引（峰）：sign_change == -2
#     peak_indices = np.where(sign_change == -2)[0] + 1
#     # 极小值索引（谷）：sign_change == 2
#     valley_indices = np.where(sign_change == 2)[0] + 1

#     # 起点和终点
#     endpoints = [0, len(cp_values)-1]

#     # 合并所有关键点
#     key_points = set(peak_indices.tolist() + valley_indices.tolist() + endpoints)

#     # 等间隔采样点
#     interval_indices = set(range(0, len(cp_values), sample_every))

#     # 最终索引
#     final_indices = sorted(key_points.union(interval_indices))
#     return final_indices
def extract_key_indices_adaptive(cp_values, action_flags=None, 
                               base_interval=10, 
                               sparse_interval=50, 
                               threshold=0.05):
    """
    自适应关键点提取算法
    
    参数:
        cp_values: 浓度数组
        action_flags: (可选) 动作标记数组，非0表示有动作，必须保留
        base_interval: 基础采样间隔（用于高变化区域，如峰值）
        sparse_interval: 稀疏采样间隔（用于低变化区域，如拖尾）
        threshold: 变化率阈值，归一化后的梯度小于此值则认为变化缓慢
    """
    n = len(cp_values)
    if n == 0: return []
    
    # 1. 强制保留点：起点、终点
    keep_mask = np.zeros(n, dtype=bool)
    keep_mask[0] = True
    keep_mask[-1] = True
    
    # 2. 极值点保留 (峰和谷)
    # 使用二阶差分符号变化判断
    delta = np.diff(cp_values)
    sign_delta = np.sign(delta)
    sign_change = np.diff(sign_delta)
    # 极值点的索引（注意 diff 导致索引偏移）
    # sign_change != 0 意味着斜率方向变了
    extrema_indices = np.where(sign_change != 0)[0] + 1
    keep_mask[extrema_indices] = True
    
    # 3. 动作点保留 (如果有)
    if action_flags is not None:
        # 找到所有发生动作的时间点 (action > 0)
        # 注意：有时候 action 是持续的，这里取动作开始的瞬间
        action_indices = np.where(action_flags > 0)[0]
        keep_mask[action_indices] = True

    # 4. 梯度自适应填充
    # 计算归一化梯度（变化率）
    grad = np.abs(np.gradient(cp_values))
    # 防止分母为0，归一化到 0~1
    if np.max(grad) > 0:
        norm_grad = grad / np.max(grad)
    else:
        norm_grad = np.zeros_like(grad)
        
    last_idx = 0
    for i in range(1, n):
        # 如果该点已经被标记（比如是极值点或动作点），更新 last_idx
        if keep_mask[i]:
            last_idx = i
            continue
            
        # 决定当前步长
        # 如果变化剧烈 (梯度 > 阈值) -> 使用短步长 (base_interval)
        # 如果变化缓慢 (梯度 <= 阈值) -> 使用长步长 (sparse_interval)
        current_step_size = base_interval if norm_grad[i] > threshold else sparse_interval
        
        # 检查距离上一个保留点的距离
        if i - last_idx >= current_step_size:
            keep_mask[i] = True
            last_idx = i
            
    # 5. 返回排序后的索引列表
    final_indices = np.where(keep_mask)[0].tolist()
    return final_indices
    # ---------------------------
    # 药代动力学参数计算
    # ---------------------------
def build_infusion_function(infusion_df: pd.DataFrame) -> Callable:
    time_points = []
    rate_points = []

    for _, row in infusion_df.iterrows():
        start_time = row['dose_time']
        dose = row['dose']
        duration = row['duration']
        rate = dose/duration
        end_time =start_time + duration
        if duration > 0: 
            time_points.extend([start_time, end_time])
            rate_points.extend([rate, rate])
            time_points.append(end_time)  # 小偏移防止插值不连贯
            rate_points.append(0.0)
            # time_points.append(end_time)  # 小偏移防止插值不连贯
            # rate_points.append(0.0)

    # 处理Bolus（转换为狄拉克Delta函数的近似）
    time_arr = np.array(time_points)
    rate_arr = np.array(rate_points)
    sorted_idx = np.lexsort((-rate_arr, time_arr))
    time_points = time_arr[sorted_idx]
    rate_points = rate_arr[sorted_idx]
    if len(time_points) == 0:
        # 没有给药，返回恒为 0 的函数
        interp1d_funcs = lambda t: 0.0
    else:
        interp1d_funcs = interp1d(
                time_points, rate_points, kind='previous',
                fill_value=0, bounds_error=False
            )
        
    return interp1d_funcs
    # ---------------------------
    # 药代动力学参数计算
    # ---------------------------
def pk_params(weight, alb, tpmm, sex):
    """
    根据协变量（WEIGHT, ALB, TPMM, SEX）计算药代动力学参数。
    基于NONMEM poppk模型。
    
    参数:
        weight: 体重 (kg)
        alb: 白蛋白 (g/L)
        tpmm: TPMM协变量 (0 或 1)
        sex: 性别 (0=女性, 1=男性)
    
    返回:
        (V1, CL, V2, VM0, KM, KDES, Q): PK参数元组
    """
    
    # THETA参数（来自NONMEM）
    THETA_CL = 0.1      # CL的基础值 (L/h)
    THETA_V1 = 4.09     # V1的基础值 (L)
    THETA_Q = 1.54      # Q (L/h)
    THETA_V2 = 3.06     # V2 (L)
    THETA_KM = 0.93     # KM (mg/L), FIX
    THETA_VM0 = 49.92   # VM0 (mg/h)
    THETA_KDES = 0.0312 # KDES (1/h)
    
    # 协变量效应参数
    THETA_WEIGHT_CL = 0.451   # WEIGHT on CL的指数
    THETA_ALB_CL = -1.149     # ALB on CL的指数
    THETA_TPMM_CL = 0.806     # TPMM on CL的系数
    THETA_WEIGHT_V1 = 0.375   # WEIGHT on V1的指数
    THETA_SEX_V1 = -0.205     # SEX on V1的系数
    
    # 参考值
    WEIGHT_REF = 78.6  # kg
    ALB_REF = 37.0     # g/L
    
    # 计算CL的协变量效应
    CLWEIGHT = (weight / WEIGHT_REF) ** THETA_WEIGHT_CL
    CLALB = (alb / ALB_REF) ** THETA_ALB_CL
    if tpmm == 1:
        CLTPMM = 1 + THETA_TPMM_CL
    else:
        CLTPMM = 1.0
    
    # 计算TVCL (典型值)
    TVCL = THETA_CL * CLWEIGHT * CLALB * CLTPMM
    
    # 计算V1的协变量效应
    V1WEIGHT = (weight / WEIGHT_REF) ** THETA_WEIGHT_V1
    if sex == 0:  # 女性
        V1SEX = 1 + THETA_SEX_V1
    else:  # 男性 (sex == 1)
        V1SEX = 1.0
    
    # 计算TVV1 (典型值)
    TVV1 = THETA_V1 * V1WEIGHT * V1SEX
    
    # 其他参数（无协变量效应）
    Q = THETA_Q
    V2 = THETA_V2
    KM = THETA_KM
    VM0 = THETA_VM0
    KDES = THETA_KDES
    
    # 返回参数，顺序与pk_model期望的一致: (V1, CL, V2, VM0, KM, KDES, Q)
    return (TVV1, TVCL, V2, VM0, KM, KDES, Q)

# ---------------------------
# 药代动力学模型
# ---------------------------
def pk_model(t, y, params, id_data):


    A1 , A2 = y  # 中央室药量
    dose_func = build_infusion_function(id_data)
    infusion_rate = dose_func(t)  # 更新输注速率
    V1, CL, V2, VM0, KM, KDES, Q = params

    VM  = VM0 * np.exp(-KDES * t)  # 时变 Vmax

    # 衍生参数
    K10 = CL / V1
    K12 = Q / V1
    K21 = Q / V2
    

    dA1dt = infusion_rate -  K10 * A1 - (VM * A1 / (KM + A1)) - K12 * A1 + K21 * A2
    dA2dt = K12 * A1 - K21 * A2

    return [dA1dt, dA2dt]
    
    # ---------------------------
# 多次给药模拟（改进版：提高数值精度，确保峰值单调性）
# ---------------------------
def simulate_doses(params, id_data, dose_time,solve_interval):
    """
    改进的多次给药模拟函数：
    1. 提高数值积分精度（rtol=1e-8, atol=1e-10）
    2. 使用更精细的时间步长（每小时间隔至少40个点）
    3. 添加求解失败时的备选方案
    
    参数:
        params: (V1, CL, V2, VM0, KM, KDES, Q) 元组
        dose_times_list: 给药时间列表
        dose_lst: 剂量列表
    """
    initial_conditions = [0, 0]  # [A1, A2] 两个状态
    all_t, all_Cp, all_C1 = np.array([]), np.array([]), np.array([])
    all_C3 = np.array([])  # 添加C3数组
    current_y = initial_conditions.copy()

    for dose_num in range(len(dose_time)-1):
        # 正常给药间隔
        dose_interval = dose_time[dose_num + 1] - dose_time[dose_num]
        t_span = (dose_time[dose_num], dose_time[dose_num + 1])
        
        #     # 使用更精细的时间步长：增加到每小时间隔至少40个点
        # min_points = max(1000, int(dose_time[1] - dose_time[0] * 1000 + 1))
        # t_eval = np.linspace(0, int(dose_time[-1] - dose_time[0]), min_points)
        # t_span = (0, int(dose_time[-1] - dose_time[0]) + 0.01)
        #根据时间制定步长，每天4个点
        points_num = int(dose_interval * solve_interval + 1)
        t_eval = np.linspace(dose_time[dose_num], dose_time[dose_num + 1], points_num)
        # 使用更严格的积分精度设置
        sol = solve_ivp(
            fun=pk_model,
            t_span=t_span,
            y0=current_y,
            args=(params, id_data,),
            t_eval=t_eval,
            method='BDF',  # BDF方法适合刚性问题
            rtol=1e-8,     # 相对容差：提高到1e-8
            atol=1e-10,    # 绝对容差：提高到1e-10
            dense_output=False  # 不使用密集输出以提高精度
        )
        
        # 检查求解是否成功
        if not sol.success:
            print(f"Warning: solve_ivp failed, message: {sol.message}")
            # 尝试使用RK45方法作为备选
            sol = solve_ivp(
                fun=pk_model,
                t_span=t_span,
                y0=current_y,
                args=(params, id_data,),
                t_eval=t_eval,
                method='RK45',
                rtol=1e-8,
                atol=1e-10
            )
        
        # params顺序: (V1, CL, V2, VM0, KM, KDES, Q)
        V1 = params[0]
        V2 = params[2]
        current_y = [sol.y[0][-1], sol.y[1][-1]]
        # 计算浓度：C = A / V
        if len(all_t) == 0:
            Cp = (sol.y[0] / V1)  # 中央室浓度，转换为ng/mL (假设剂量单位是mg)
            segment_t = sol.t
        else:
            Cp = (sol.y[0] / V1)[1:]  # 中央室浓度，转换为ng/mL (假设剂量单位是mg)
            segment_t = sol.t[1:]
        
        all_t = np.concatenate([all_t, segment_t])
        all_Cp = np.concatenate([all_Cp, Cp])
        
        # 使用更精确的状态传递：使用插值得到精确的终点值
        
        
        # 确保状态值非负（物理约束）
        current_y = [max(0, y) for y in current_y]
        
        C3 = (sol.y[1] / V2)  # 周边室浓度
        all_C3 = np.concatenate([all_C3, C3])
    
    return all_t, all_Cp, all_C3

def calculate_pk(id_data, dose_time, weight, alb, tpmm, sex,solve_interval):
    """
    计算药代动力学曲线
    
    Args:
        dose: 剂量列表
        dose_time: 给药时间列表
        meal: 膳食状态
        CYP3Ai: CYP3A抑制剂状态
        ensure_monotonicity: 是否确保峰值单调性
    """
    params = pk_params(weight, alb, tpmm, sex)
    t, Cp, C3 = simulate_doses(params, id_data, dose_time, solve_interval)
    
    # 后处理：确保浓度非负
    Cp = np.maximum(Cp, 0.0)
    C3 = np.maximum(C3, 0.0)

    return t, Cp, C3


def generate_pk(input_dose_cov_path: str, output_pk_path: str,solve_interval: int) -> None:
    """
    生成PK数据，可选择性地剔除违反峰值单调性的数据
    
    Args:
        input_dose_cov_path: 输入剂量和协变量数据路径
        output_pk_path: 输出PK数据路径
        ensure_monotonicity: 是否在生成过程中确保单调性（已移除修正功能）
        verify: 是否验证峰值单调性
        filter_violations: 是否剔除违反峰值单调性的数据
    """
    input_cov = pd.read_csv(input_dose_cov_path)
    outputs = []
    #随机抽取10个output画图（只在保留的数据中抽取）
    np.random.seed(42)
    
    # 按ID分组处理时序数据
    for id_val in input_cov['ID'].unique():
        id_data = input_cov[input_cov['ID'] == id_val].sort_values('dose_time').reset_index(drop=False)
        #直接读取一个子表格
        # 从时序数据中提取剂量和给药时间列表
        
        dose_time = id_data["dose_time"].to_list()
        dose = id_data['dose'].to_list()
        # 获取协变量（每个ID的协变量值相同，取第一行即可）
        first_row = id_data.iloc[0]
        # 注意：这里仍然使用meal和CYP3Ai，如果dara药物需要不同的协变量，需要修改pk_params函数
        # 暂时使用默认值或从数据中读取（如果存在）
        weight = first_row.get('WEIGHT', 0)  # 如果不存在meal列，使用默认值0
        alb = first_row.get('ALB', 0)  # 如果不存在CYP3Ai列，使用默认值0
        tpmm = first_row.get('TPMM',0)
        sex = first_row.get('SEX',0)
        
        t, Cp, C3 = calculate_pk(id_data,dose_time, weight, alb, tpmm, sex, solve_interval)
        
        output = pd.DataFrame({"ID": id_val, "time": t, "Cp": Cp})

        # 这里切换为：保留最能体现曲线形状的点，尤其是每一段的最高点、最低点、拐点等等
        # 主要方法：1. 保留每个峰值、谷值、拐点；2. 保留头/尾点；3. 依然可选等间隔点
        cp_values = output["Cp"].values
        id_data["dose_duration"] = id_data["dose_time"]+id_data["duration"]
        action_time = np.concatenate([id_data["dose_time"].values, id_data["dose_duration"].values])
        #根据action发生的时间点，去输出中找到每个时间点最接近的时间对应的索引
        action_indices = []
        for time in action_time:
            closest_index = np.argmin(np.abs(output["time"] - time))
            action_indices.append(closest_index)
        action_flags = np.zeros(len(output))
        action_flags[action_indices] = 1
        final_indices = extract_key_indices_adaptive(cp_values, action_flags=action_flags)
        output = output.iloc[final_indices].reset_index(drop=True)
        print(f"ID:{id_val} 数据已生成，峰值：{max(cp_values)},稳态谷浓度{min(cp_values[-100:])},保留点数：{len(final_indices)}")
        # output = output[np.abs((output["time"])*10 % 1) < 1e-8]  # 保留0.5整数倍的点（浮点精度容差）
        outputs.append(output)
    
    # 从保留的数据中随机抽取画图
    if len(outputs) > 0:
        np.random.seed(42)
        random_indices = np.random.choice(len(outputs), min(10, len(outputs)), replace=False)
        for idx in random_indices:
            output = outputs[idx]
            row_id = output['ID'].unique()[0]
            plt.figure(figsize=(10, 10))
            plt.plot(output["time"], output["Cp"], label='Cp', color='blue')
            plt.legend()
            plt.savefig(f"data/dara/simulated_data/output_{row_id}_pk_new_diffkeepall.png")
            plt.close()
    
    # 保存有效数据
    if len(outputs) > 0:
        simulation_output = pd.concat(outputs, ignore_index=True)
        simulation_output.to_csv(output_pk_path, index=False)
        print(f"CSV文件已生成：{output_pk_path}")
    else:
        print("Warning: 没有有效数据可以保存！")
        return
    


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/dara/simulated_data/generate_dose_cov.csv")
    parser.add_argument("--output", type=str, default="data/dara/simulated_data/generate_PK.csv")
    parser.add_argument("--solve_interval", type=int, default=20)
    args = parser.parse_args()
    generate_pk(args.input, args.output, args.solve_interval)