import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
# import cma  # CMA-ES 优化库
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from typing import Callable, List, Tuple, Union
from sklearn.metrics import mean_squared_error
from joblib import Parallel, delayed

# 加载数据
pc_pa_feature = pd.read_csv("data/dara/poppk_data/pc_feature.csv")
pred_param = pd.read_csv("data/dara/poppk_data/feature_data.csv").dropna()

infusion_list = ['ID','TIME','AMT','RATE']
infusion_rate = pc_pa_feature[infusion_list]
infusion_schedule = infusion_rate.dropna(subset=['AMT'])
infusion_schedule.loc[:, 'DURATION'] = round(infusion_rate['AMT']/infusion_rate['RATE'],2)
infusion_schedule.loc[infusion_schedule['AMT'] == 0, 'DURATION'] = 0

def build_infusion_function(infusion_df: pd.DataFrame) -> Callable:
    time_points = []
    rate_points = []

    for _, row in infusion_df.iterrows():
        start_time = row['TIME']
        rate = row['RATE']
        duration = row['DURATION']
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

class PKModel:
    def __init__(self,  infusion_func: Callable[[Union[float, np.ndarray]], float], infusion_df: pd.DataFrame, pk_params: pd.DataFrame, time_points: np.ndarray):
        # 初始化模型参数（示例值，需根据实际情况调整）
        self.infusions = infusion_func
        self.infusion_df = infusion_df
        self.pk_params = pk_params
        self.output_times = time_points
        self.switch_times = set()
        self.current_rate = 0.0
        # self.switch_times = set() # 记录已处理的开关时间


    def pk_rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        """微分方程右侧函数"""
        A1 , A2 = y  # 中央室药量
        self.infusion_rate = self.infusions(t)  # 更新输注速率
        
        V1 = self.pk_params['V1']
        CL = self.pk_params['CL']
        V2 = self.pk_params['V2']
        VM0 = np.median(pred_param['VM0'])
        KM = self.pk_params['KM']
        KDES = self.pk_params['KDES']
        Q =   self.pk_params['Q']
        
        
        # KM  =  0.93
        # KDES = 0.024
        # Q = 1.675
        VM  = VM0 * np.exp(-KDES * t)  # 时变 Vmax

        # 衍生参数
        K10 = CL / V1
        K12 = Q / V1
        K21 = Q / V2
        

        dA1dt = self.infusion_rate -  K10 * A1 - (VM * A1 / (KM + A1)) - K12 * A1 + K21 * A2
        dA2dt = K12 * A1 - K21 * A2
        return np.array([dA1dt, dA2dt])


    def simulate_conc(self, t_span: Tuple[float, float], y0: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        y0 = np.array([0.0, 0.0]) if y0 is None else y0
        
        event_times = []
        for _, infusion in self.infusion_df.iterrows():
            event_times.extend([
                infusion['TIME'],
                round(infusion['TIME'] + infusion['DURATION'],2)
            ])  
        
        all_event_times = sorted(set(event_times) | set(self.output_times))
           
        
        # 分段求解（模拟MATLAB的Restart逻辑）
        t_all, y_all = [], []
        t_start = 0

        
        for t_event in sorted(all_event_times):
            if t_event  <= t_start:
                continue
            
                
            # 求解当前段
            sol = solve_ivp(
                fun=self.n,
                t_span=(t_start, t_event),
                y0=y0,
                method='BDF',
                dense_output=True
            )
            
            
            
            # 保存结果
            t_all.append(sol.t)
            y_all.append(sol.y)
            
            # 更新初始条件
            t_start = t_event
            y0 = sol.y[:, -1].flatten()
            #result = odeint(pk_model, A0, times_sorted, args=(pk_funcs, infusion_func))
            #A1 = result[:, 0]
            
            # # 处理开关事件（更新参数）
            # self.infusion_schedule(t_start)

        t_out = np.concatenate(t_all)
        y_out = np.concatenate(y_all, axis=1)
        A1_all = y_out[0]
        C1 = A1_all / self.pk_params['V1']

        # 合并结果
            # 将结果加回时间
        df_pred = pd.DataFrame({
            'TIME': t_out,
            'C_pred': C1
        })


        return df_pred,t_out, y_out



def run_for_patient(id_val, train_df, infusion_schedule, initial_guess, sigma, bounds):
    id_data = train_df[train_df['ID'] == id_val]
    id_true_c = id_data[['TIME', 'DV']]
    time_points = id_data['TIME'].values
    patient_infusion = infusion_schedule[infusion_schedule['ID'] == id_val]
    infusion_func = build_infusion_function(patient_infusion)
    
    def cma_objective(pk_params_id):
        CL,V1,V2,KM,KDES,Q = pk_params_id
        params = {'CL': CL
                  , 'V1': V1
                  , 'V2': V2
                #   , 'VM0': VM0
                  ,'KM':KM
                  , 'KDES':KDES
                  ,'Q':Q
                  }
        
        t_start = min(time_points)
        t_end = max(time_points)
        t_span = (t_start, t_end+0.01)
        y0 = np.array([0.0, 0.0])  

        simulator = PKModel(infusion_func=infusion_func, infusion_df=patient_infusion,pk_params=params, time_points=time_points)
        df_pred, _, _ = simulator.simulate_conc(t_span,y0)

        # 对比真实浓度
        filtered_df = df_pred[df_pred['TIME'].isin(time_points)].drop_duplicates()
        df_merged = pd.merge(filtered_df, id_true_c, on='TIME', how='inner').dropna()
        loss = mean_squared_error(df_merged['C_pred'], df_merged['DV'])
        return loss
    
    result = cma.fmin(cma_objective, initial_guess, sigma, options={
        'bounds': bounds,
        'maxiter': 100,
        'tolfun': 1e-5,
        'popsize': 20,
        'verbose': -9    
    })
    best_params_id = result[0]
    param_df = pd.DataFrame([best_params_id], columns=['CL'
                                                       , 'V1'
                                                       , 'V2'
                                                    #    , 'VM0'
                                                       ,'KM'
                                                       ,'KDES'
                                                       ,'Q'
                                                    ]
                            )
    param_df_dict = param_df.to_dict(orient='records')[0]
    param_df['ID'] = id_val
    
    #预测浓度
    t_start = min(time_points)
    t_end = max(time_points)
    t_span = (t_start, t_end+0.01)
    y0 = np.array([0.0, 0.0])  

    simulator = PKModel(infusion_func=infusion_func, infusion_df=patient_infusion,pk_params=param_df_dict,time_points=time_points)
    best_pred_id, t, y = simulator.simulate_conc(t_span,y0)

    #合并浓度
    df_merged = pd.merge(best_pred_id, id_true_c, on='TIME', how='outer') 
    df_merged['ID'] = id_val
    return param_df, df_merged

def parallel_run_all(train_df, infusion_schedule, initial_guess, sigma, bounds, n_jobs=4):
    unique_ids = train_df['ID'].unique()
    results = Parallel(n_jobs=n_jobs)(
        delayed(run_for_patient)(id_val, train_df, infusion_schedule, initial_guess, sigma, bounds)
        for id_val in unique_ids
    )
    param_dfs = [res[0] for res in results]
    pred_dfs = [res[1] for res in results]
    final_best_params = pd.concat(param_dfs, ignore_index=True)
    all_pred_C = pd.concat(pred_dfs, ignore_index=True)
    return final_best_params, all_pred_C


initial_guess = [0.172
                 , 3.3
                 , 2.16
                #  , 58.6
                 ,0.93
                 ,0.024
                 , 1.675
                 ]  # 初始猜测
lower_bounds = [
    initial_guess[0] * 0.05,
    initial_guess[1] * 0.05,
    initial_guess[2] * 0.05,
    # initial_guess[3] * 0.05,
    initial_guess[3] * 0.05,
    initial_guess[4] * 0.05,
    initial_guess[5] * 0.05
]

upper_bounds = [
    initial_guess[0] * 20,
    initial_guess[1] * 20,
    initial_guess[2] * 20,
    # initial_guess[3] * 20,
    initial_guess[3] * 20,
    initial_guess[4] * 20,
    initial_guess[5] * 20
]

bounds = [lower_bounds, upper_bounds]

sigma = 0.5

final_best_params, all_pred_C = parallel_run_all(
    train_df=pc_pa_feature,
    infusion_schedule=infusion_schedule,
    initial_guess=initial_guess,
    sigma=sigma,
    bounds=bounds,
    n_jobs=8  # 根据你 CPU 核心数调整
)


def metric(y_pred,y_test):
    y_pred = y_pred.astype(float)
    y_test = y_test.astype(float)
    rmse_all = []
    mape_all = []
    mpe_all = []
    mse_all = []
    F20_all = []
    F30_all = []
    F50_all = []
    r2_pop_all = []
    rmse_ind_all = []
    r2_trend_all = []
    #train and predict and inverse_transform

    # metrics of every fold
    PE = 2*(y_test-y_pred)/(y_test+y_pred)
    PE = PE.astype(float)
    # 替换 inf 和 -inf 为 0
    PE[np.isinf(PE)] = 0
    APE = abs(PE)
    mse = ((y_pred - y_test)**2).mean()
    rmse_ind = np.sqrt(((y_pred - y_test)**2).mean(axis=0))
    rmse = np.sqrt(((y_pred - y_test)**2).mean())
    mape = np.median(APE)*100
    mpe = np.median(PE)*100
    F20 = np.count_nonzero(APE < 0.2)/np.size(APE)*100
    F30 = np.count_nonzero(APE < 0.3)/np.size(APE)*100
    F50 = np.count_nonzero(APE < 0.5)/np.size(APE)*100
    #r2_ind
    # r2_ind_sse = ((y_pred - y_test) ** 2).sum()
    # r2_ind_sst = ((y_test - y_test.mean(axis=1, keepdims=True)) ** 2).sum()
    # r2_ind = 1 - r2_ind_sse/r2_ind_sst
    #r2_pop
    r2_pop_sse = ((y_pred - y_test) ** 2).sum()
    r2_pop_sst = ((y_test - y_test.mean()) ** 2).sum()
    r2_pop = 1 - r2_pop_sse/r2_pop_sst

    #r2_trend
    test = y_test
    pred = y_pred
    parameter = np.polyfit(test, pred, 1 , full=True)
    trend = "y=%.6fx+(%.6f)"%(parameter[0][0],parameter[0][1])
    r2_trend_sse = parameter[1][0]
    r2_trend_sst = sum((np.array(pred) - sum(pred)/len(pred))**2)
    r2_trend = 1 - r2_trend_sse/r2_trend_sst
    
    #metrics append
    rmse_all.append("%.3f"%rmse)
    mape_all.append("%.2f"%mape)
    mpe_all.append("%.3f"%mpe)
    mse_all.append("%.3f"%mse)
    F20_all.append("%.2f"%F20)
    F30_all.append("%.2f"%F30)
    F50_all.append("%.2f"%F50)
    r2_pop_all.append("%.3f"%r2_pop)
    r2_trend_all.append("%.3f"%r2_trend)
    rmse_ind_all.append(rmse_ind)

    metrics_iso = pd.DataFrame({"rmse_all": rmse_all,
                                "mape_all": mape_all,
                                "mpe_all": mpe_all,
                                "mse_all": mse_all,
                                "F20_all": F20_all,
                                "F30_all": F30_all,
                                "F50_all": F50_all,
                                "r2_pop_all": r2_pop_all,
                                "r2_trend_all":r2_trend_all})
    return metrics_iso


df_pred_true_filter = all_pred_C.dropna(subset=['DV']).reset_index(drop=True).copy()
df_pred_true_filter = df_pred_true_filter[~((df_pred_true_filter['DV'] == 0) & (df_pred_true_filter['C_pred'] == 0))]
metric_all = metric(df_pred_true_filter['C_pred'].values,df_pred_true_filter['DV'].values)

group = 'vm'

final_best_params.to_csv(f'CMA_result/ALL_best_params_whole_{group}.csv', index=False)
all_pred_C.to_csv(f'CMA_result/ALL_best_conc_whole_{group}.csv', index=False)
metric_all.to_csv(f'CMA_result/metric_{group}.csv', index=False)