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
def pk_params(meal, inhibitor):
    """
    根据膳食状态与CYP3A抑制剂状态返回药代参数。
    """
    
    # 固定群体参数（与NONMEM一致）
    CL_F = 1090    # L/h
    Q_F  = 527     # L/h
    V2_F = 1210    # L
    V3_F = 4880    # L
    Ka   = 0.441   # 1/h
    ALAG1 = 0.228  # h
    
    # 零级输入持续时间与生物利用度调整
    fasted_on_D1 = 1.27
    fed_on_D1    = 3.29
    fasted_on_F1 = 0.666
    fed_on_F1    = 1.61
    mod_inh_on_F1  = 2.22
    stro_inh_on_F1 = 3.09

    # 根据膳食状态确定 D1 和 F1（生物利用度）
    if meal == 1:  # fed
        D1 = fed_on_D1
        meal_F1 = fed_on_F1
    else:          # fasted
        D1 = fasted_on_D1
        meal_F1 = fasted_on_F1

    # 抑制剂对 F1 的乘性影响
    if inhibitor == 0:
        F1 = meal_F1
    elif inhibitor == 1:
        F1 = meal_F1 * mod_inh_on_F1
    elif inhibitor == 2:
        F1 = meal_F1 * stro_inh_on_F1
    else:
        raise ValueError("inhibitor should be 0, 1, or 2")

    return CL_F, Q_F, V2_F, V3_F, Ka, ALAG1, D1, F1

# ---------------------------
# 药代动力学模型
# ---------------------------
def pk_model(t, y, params, dose):
    """
    药代动力学微分方程系统：
    零级输入到储库室（A1），再以一级速率Ka吸收进入中央室（A2），中央室与外周室（A3）间分布。
    """

    A1, A2, A3 = y
    CL_F, Q_F, V2_F, V3_F, Ka, ALAG1, D1, F1 = params

    k20 = CL_F / V2_F
    k23 = Q_F / V2_F
    k32 = Q_F / V3_F
    # 零级输入速率
    Rin = (F1 * dose) / D1

    # 仅在 [ALAG1, ALAG1 + D1] 期间输入（包含边界）
    if ALAG1 <= t <= (ALAG1 + D1):
        input_rate = Rin
    else:
        input_rate = 0.0

    # ODE系统
    dA1dt = input_rate - Ka * A1
    dA2dt = Ka * A1 - (k20 + k23) * A2 + k32 * A3
    dA3dt = k23 * A2 - k32 * A3

    return [dA1dt, dA2dt, dA3dt]
    
    # ---------------------------
# 多次给药模拟（改进版：提高数值精度，确保峰值单调性）
# ---------------------------
def simulate_doses(params, id_data, dose_time, solve_interval, t_span_5):
    """
    改进的多次给药模拟函数：
    1. 提高数值积分精度（rtol=1e-8, atol=1e-10）
    2. 使用更精细的时间步长（每小时间隔至少40个点）
    3. 添加求解失败时的备选方案
    """
    initial_conditions = [0, 0, 0]
    all_t, all_Cp, all_C1, all_C3 = np.array([]), np.array([]), np.array([]), np.array([])
    current_y = initial_conditions.copy()
    for dose_num in range(len(dose_time)):
        # 正常给药间隔
        if dose_num == len(dose_time) - 1:
            dose_interval = t_span_5
        else:
            dose_interval = dose_time[dose_num + 1] - dose_time[dose_num]
        dose = id_data[id_data["dose_time"] == dose_time[dose_num]]["dose"].reset_index(drop=True).values[0]
        t_span = (0, dose_interval)
        
        #根据时间制定步长，每天24个点
        points_num = int(dose_interval * solve_interval + 1)
        t_eval = np.linspace(0, dose_interval, points_num)

        # 使用更严格的积分精度设置
        sol = solve_ivp(
            fun=pk_model,
            t_span=t_span,
            y0=current_y,
            args=(params, dose,),
            t_eval=t_eval,
            method='BDF',  # BDF方法适合刚性问题
            rtol=1e-8,     # 相对容差：提高到1e-8
            atol=1e-10,    # 绝对容差：提高到1e-10
            dense_output=False  # 不使用密集输出以提高精度
        )
        
        # 检查求解是否成功
        if not sol.success:
            print(f"Warning: solve_ivp failed at dose_num={dose_num}, message: {sol.message}")
            # 尝试使用RK45方法作为备选
            sol = solve_ivp(
                fun=pk_model,
                t_span=t_span,
                y0=current_y,
                args=(params, dose,),
                t_eval=t_eval,
                method='RK45',
                rtol=1e-8,
                atol=1e-10
            )
        

        if len(all_t) == 0:
            Cp = (sol.y[1] / params[2]) * 1000   # 中央室浓度，转换为ng/mL (假设剂量单位是mg)
            segment_t = sol.t
        else:
            Cp = (sol.y[1] / params[2])[1:] * 1000   # 中央室浓度，转换为ng/mL (假设剂量单位是mg)
            segment_t = sol.t[1:]
        
        Cp = (sol.y[1] / params[2]) * 1000  # 转换为ng/mL
        segment_t = sol.t + dose_time[dose_num]
        
        
        all_t = np.concatenate([all_t, segment_t])
        all_Cp = np.concatenate([all_Cp, Cp])
        
        # 使用更精确的状态传递：使用插值得到精确的终点值
        current_y = [sol.y[0][-1], sol.y[1][-1], sol.y[2][-1]]
        
        # 确保状态值非负（物理约束）
        current_y = [max(0, y) for y in current_y]
        
        C1 = (sol.y[0] / params[2]) * 1000
        C3 = (sol.y[2] / params[3]) * 1000
        all_C1 = np.concatenate([all_C1, C1])
        all_C3 = np.concatenate([all_C3, C3])
    
    return all_t, all_Cp, all_C1, all_C3

def calculate_pk(id_data, dose_time, meal, CYP3Ai,solve_interval,t_span_5):
    """
    计算药代动力学曲线
    
    Args:
        dose: 剂量列表
        dose_time: 给药时间列表
        meal: 膳食状态
        CYP3Ai: CYP3A抑制剂状态
        ensure_monotonicity: 是否确保峰值单调性
    """
    params = pk_params(meal, CYP3Ai)
    t, Cp, C1, C3 = simulate_doses(params, id_data, dose_time, solve_interval,t_span_5)
    
    # 后处理：确保浓度非负
    Cp = np.maximum(Cp, 0.0)
    C3 = np.maximum(C3, 0.0)

    return t, Cp, C1, C3
    
def generate_pk(input_dose_cov_path: str, output_pk_path: str,solve_interval: int,t_span_5: int) -> None:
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
        dose = id_data['dose'].tolist()
        # 获取协变量（每个ID的协变量值相同，取第一行即可）
        first_row = id_data.iloc[0]
        # 注意：这里仍然使用meal和CYP3Ai，如果ibru药物需要不同的协变量，需要修改pk_params函数
        # 暂时使用默认值或从数据中读取（如果存在）
        meal = first_row.get('meal', 0)  # 如果不存在meal列，使用默认值0
        CYP3Ai = first_row.get('CYP3Ai', 0)  # 如果不存在CYP3Ai列，使用默认值0

        
        t, Cp, C1, C3= calculate_pk(id_data,dose_time, meal, CYP3Ai, solve_interval,t_span_5)
        
        output = pd.DataFrame({"ID": id_val, "time": t, "Cp": Cp})
        cp_values = output["Cp"].values
        # 这里切换为：保留最能体现曲线形状的点，尤其是每一段的最高点、最低点、拐点等等
        # 主要方法：1. 保留每个峰值、谷值、拐点；2. 保留头/尾点；3. 依然可选等间隔点
        action_time = id_data["dose_time"].values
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
            plt.savefig(f"data/ibru/simulated_data/output_{row_id}_pk_new_diffkeep1.png")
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
    parser.add_argument("--input", type=str, default="data/ibru/simulated_data/generate_dose_cov_test.csv")
    parser.add_argument("--output", type=str, default="data/ibru/simulated_data/generate_PK_test.csv")
    parser.add_argument("--solve_interval", type=int, default=20)#每小时20个点
    parser.add_argument("--t_span_5", type=int, default=48)#5个半衰期
    args = parser.parse_args()
    generate_pk(args.input, args.output, args.solve_interval, args.t_span_5)