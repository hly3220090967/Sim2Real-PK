import os
import subprocess
import random
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd

from plot.get_valid import generate_rollout_simulation_data_for_figure5a
from plot.Figure4D import extract_auc0_inf_from_result


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 路径配置（根据你之前的命令写死，方便直接运行）
ALL_DATA_PATH = os.path.join(PROJECT_ROOT, "data/dara/finetune_data/all_data.csv")
ROLLOUT_PATH = os.path.join(
    PROJECT_ROOT, "data/dara/post_simul/rollout_simulation_data.csv"
)

NORMALIZER_PATH = os.path.join(
    PROJECT_ROOT,
    "log/finetune/RNN-residue-model_size=M-log_id=0119_dara_pop_highdim_256_cmax0.1_lr0.0005_3/model/normalizer.pkl",
)
MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "log/finetune/RNN-residue-model_size=M-log_id=0119_dara_pop_highdim_256_cmax0.1_lr0.0005_3/model/models_300.pth",
)


def build_strategy(
    n7: int,
    n14: int,
    n21: int,
    dose_mg_per_kg: float = 16.0,
    duration_days: float = 7.0 / 24.0,
    start_time: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    构造一个给药策略：
    - 先给 n7 次 Q7W
    - 再给 n14 次 Q2W (14天)
    - 再给 n21 次 Q3W (21天)
    """
    events: List[Dict[str, Any]] = []
    t = float(start_time)

    for _ in range(n7):
        events.append(
            {
                "time": t,
                "dose_mg_per_kg": dose_mg_per_kg,
                "duration_days": duration_days,
            }
        )
        t += 7.0

    for _ in range(n14):
        events.append(
            {
                "time": t,
                "dose_mg_per_kg": dose_mg_per_kg,
                "duration_days": duration_days,
            }
        )
        t += 14.0

    for _ in range(n21):
        events.append(
            {
                "time": t,
                "dose_mg_per_kg": dose_mg_per_kg,
                "duration_days": duration_days,
            }
        )
        t += 21.0

    return events


def pick_fixed_patient_id(all_data_path: str, seed: int = 42) -> float:
    """从 all_data.csv 中随机抽取一个 ID，之后在所有策略中保持不变。"""
    df = pd.read_csv(all_data_path)
    base_at_time0 = df[df["time"] == 0.0].copy()
    ids = sorted(base_at_time0["ID"].unique())
    if len(ids) == 0:
        raise ValueError("No IDs found in all_data.csv (time == 0.0).")

    random.seed(seed)
    np.random.seed(seed)
    patient_id = float(random.choice(ids))
    print(f"[INFO] Chosen fixed patient ID: {patient_id}")
    return patient_id


def run_finetune_one_strategy(
    log_id: str,
    device: str = "cuda",
) -> str:
    """
    对当前 ROLLOUT_PATH 里的策略跑一次 finetune_linear.py。
    返回该次运行生成的 result CSV 路径。
    """
    model_dir = os.path.join(
        PROJECT_ROOT, f"log/finetune/RNN-residue-model_size=M-log_id={log_id}"
    )
    result_csv_path = os.path.join(model_dir, "result", "mode=valid_epoch=0.csv")

    cmd = [
        "python",
        "finetune_linear.py",
        "--model-type",
        "RNN-residue",
        "--drug_name",
        "dara",
        "--task",
        "finetune",
        "--log-id",
        log_id,
        "--train-path",
        os.path.relpath(ALL_DATA_PATH, PROJECT_ROOT),
        "--valid-path",
        os.path.relpath(ROLLOUT_PATH, PROJECT_ROOT),
        "--normalizer-path",
        os.path.relpath(NORMALIZER_PATH, PROJECT_ROOT),
        "--model-path",
        os.path.relpath(MODEL_PATH, PROJECT_ROOT),
        "--base_pop_dim",
        "4",
        "--device",
        device,
        "--train_epochs",
        "1",
        "--save_interval",
        "5",
        "--output-epoch",
        "-1",
        "--model_lr",
        "0.0005",
        "--high_dim_embed_dim",
        "256",
        "--cmax_scale",
        "0.1",
    ]

    print(f"[INFO] Running finetune_linear.py with log_id={log_id} ...")
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)

    if not os.path.exists(result_csv_path):
        raise FileNotFoundError(f"Result CSV not found: {result_csv_path}")

    return result_csv_path


def compute_peak_conc(result_csv_path: str, patient_id: float) -> float:
    """计算指定 ID 的 peak（全程最大浓度）。"""
    df = pd.read_csv(result_csv_path)
    sub = df[df["ID"] == patient_id]
    if sub.empty:
        raise ValueError(
            f"Patient ID {patient_id} not found in result CSV {result_csv_path}"
        )
    if "predict_ven_p" not in sub.columns:
        raise ValueError("Column 'predict_ven_p' not found in result CSV.")
    return float(sub["predict_ven_p"].max())


# def main():
#     # 1. 固定一个病人 ID
#     patient_id = pick_fixed_patient_id(ALL_DATA_PATH, seed=42)

#     # 2. 构造一批候选策略
#     total_doses = 30  # 总给药次数，可以按需调整
#     strategies: List[Tuple[str, List[Dict[str, Any]]]] = []
#     idx = 0
#     for n7 in [4, 6, 8]:
#         for n14 in [4, 6, 8, 10, 12]:
#             n21 = total_doses - n7 - n14
#             if n21 < 0:
#                 continue
#             label = f"n7={n7}, n14={n14}, n21={n21}"
#             events = build_strategy(n7=n7, n14=n14, n21=n21)
#             strategies.append((label, events))
#             idx += 1

#     print(f"[INFO] Total candidate strategies: {len(strategies)}")

#     results = []
#     all_timeseries = []

#     # 3. 逐个策略：
#     for idx, (label, dose_events) in enumerate(strategies, start=1):
#         print("\n" + "=" * 60)
#         print(f"[STRATEGY {idx}] {label}")
#         print("=" * 60)

#         # 3.1 生成该策略对应的 roll-out 数据
#         generate_rollout_simulation_data_for_figure5a(
#             all_data_path=os.path.relpath(ALL_DATA_PATH, PROJECT_ROOT),
#             output_path=os.path.relpath(ROLLOUT_PATH, PROJECT_ROOT),
#             patient_id=patient_id,
#             dose_events=dose_events,
#         )

#         # 3.2 跑一次 finetune_linear.py
#         log_id = f"0126_fig5A_s{idx}"
#         result_csv_path = run_finetune_one_strategy(log_id=log_id, device="cuda")

#         # 3.3 读取 AUC0-inf 和稳态谷浓度
#         id_auc_dict, id_trough_dict = extract_auc0_inf_from_result(result_csv_path)
#         auc = id_auc_dict.get(float(patient_id), np.nan)
#         trough = id_trough_dict.get(float(patient_id), np.nan)

#         # 3.4 计算全程峰浓度
#         cmax = compute_peak_conc(result_csv_path, patient_id)

#         ok = (trough > 140.0) and (cmax < 1000.0)
#         print(
#             f"[METRICS] AUC0-inf={auc:.3f}, "
#             f"trough={trough:.3f}, Cmax={cmax:.3f}, "
#             f"OK={ok}"
#         )

#         results.append(
#             {
#                 "strategy_idx": idx,
#                 "label": label,
#                 "log_id": log_id,
#                 "patient_id": patient_id,
#                 "AUC0_inf": auc,
#                 "trough": trough,
#                 "Cmax": cmax,
#                 "OK": ok,
#             }
#         )

#         # 3.5 收集该策略的时序预测结果 + 给药信息（仅当前固定病人）
#         try:
#             res_df = pd.read_csv(result_csv_path)
#             rollout_df = pd.read_csv(ROLLOUT_PATH)

#             # 只保留该病人的数据并按时间排序
#             res_id = (
#                 res_df[res_df["ID"] == patient_id]
#                 .copy()
#                 .sort_values("time")
#             )
#             rollout_id = (
#                 rollout_df[rollout_df["ID"] == patient_id]
#                 .copy()
#                 .sort_values("time")
#             )

#             # 合并预测 + 给药信息（按 ID 和 time 对齐）
#             merge_cols = ["ID", "time"]
#             dose_cols = [c for c in ["ID", "time", "dose", "duration", "dose_time"] if c in rollout_id.columns]
#             ts = pd.merge(
#                 res_id,
#                 rollout_id[dose_cols],
#                 on=merge_cols,
#                 how="left",
#             )

#             ts["strategy_idx"] = idx
#             ts["label"] = label
#             ts["log_id"] = log_id

#             all_timeseries.append(ts)
#         except Exception as e:
#             print(f"[WARN] Failed to collect time-series data for strategy {idx}: {e}")

#     # 4. 汇总保存
#     out_df = pd.DataFrame(results)
#     out_path = os.path.join(PROJECT_ROOT, "figure5A_strategy_search_results.csv")
#     out_df.to_csv(out_path, index=False)
#     print("\n" + "=" * 60)
#     print(f"[DONE] Saved strategy search results to: {out_path}")
#     print("=" * 60)

#     # 打印满足条件的策略
#     ok_df = out_df[out_df["OK"] == True]
#     if not ok_df.empty:
#         print("\n[OK STRATEGIES] (trough > 140 and cmax < 800)")
#         print(ok_df[["strategy_idx", "label", "AUC0_inf", "trough", "Cmax", "log_id"]])
#     else:
#         print("\n[WARN] No strategy met trough > 140 and cmax < 800 under current grid.")

#     # 5. 汇总保存所有策略的时序结果（预测浓度 + 给药信息）
#     if all_timeseries:
#         ts_df = pd.concat(all_timeseries, ignore_index=True)
#         ts_path = os.path.join(PROJECT_ROOT, "figure5A_timeseries.csv")
#         ts_df.to_csv(ts_path, index=False)
#         print(f"[DONE] Saved time-series data for all strategies to: {ts_path}")
def compute_penalty(trough: float, cmax: float, time_ctrough: float) -> float:
    """
    无梯度优化用的目标函数（越小越好）：
    - trough 希望 > 140
    - Cmax 希望 < 400
    对不满足阈值的部分施加平方惩罚。
    """
    under_trough = max(0.0, 236 - float(trough))
    over_cmax = max(0.0, float(cmax) - 907.0)
    time_to_trough = max(0.0, float(time_ctrough))
    return under_trough ** 2 + over_cmax ** 2 + time_to_trough ** 2


def main():
    # 1. 固定一个病人 ID
    patient_id = pick_fixed_patient_id(ALL_DATA_PATH, seed=42)

    # 2. 无梯度优化搜索给药策略（在离散的 (n7, n14, n21) 空间上做邻域搜索）
    total_doses = 25  # 总给药次数，可以按需修改
    # 初始策略：例如 8 次 Q7W + 8 次 Q2W + 剩余 Q3W
    current_n7 = 3
    current_n14 = 18
    current_n21 = total_doses - current_n7 - current_n14
    if current_n21 < 0:
        raise ValueError("Initial (n7, n14) 与 total_doses 不兼容，请调整。")

    evaluated: Dict[Tuple[int, int], Dict[str, Any]] = {}
    results = []
    all_timeseries = []
    strategy_counter = 0
    max_iters = 50  # 最大迭代次数，防止死循环

    for it in range(1, max_iters + 1):
        print("\n" + "=" * 60)
        print(f"[ITER {it}] 当前策略: n7={current_n7}, n14={current_n14}, n21={current_n21}")
        print("=" * 60)

        key = (current_n7, current_n14)

        # 3.1 评估当前策略（如果还没评估）
        if key not in evaluated:
            strategy_counter += 1
            label = f"n7={current_n7+1}, n14={current_n14}, n21={current_n21}"
            dose_events = build_strategy(current_n7, current_n14, current_n21)

            # 生成 roll-out 数据
            generate_rollout_simulation_data_for_figure5a(
                all_data_path=os.path.relpath(ALL_DATA_PATH, PROJECT_ROOT),
                output_path=os.path.relpath(ROLLOUT_PATH, PROJECT_ROOT),
                patient_id=patient_id,
                dose_events=dose_events,
            )

            # 跑一次 finetune_linear.py
            log_id = f"0126_fig5A_s{strategy_counter}"
            result_csv_path = run_finetune_one_strategy(log_id=log_id, device="cuda")

            # 读取 AUC0-inf 和稳态谷浓度
            id_auc_dict, id_max_trough_dict, id_min_trough_dict, id_min_trough_time_dict = extract_auc0_inf_from_result(result_csv_path)
            auc = id_auc_dict.get(float(patient_id), float("nan"))
            max_trough = id_max_trough_dict.get(float(patient_id), float("nan"))
            min_trough = id_min_trough_dict.get(float(patient_id), float("nan"))
            min_trough_time = id_min_trough_time_dict.get(float(patient_id), float("nan"))
            # 计算全程峰浓度
            cmax = compute_peak_conc(result_csv_path, patient_id)

            ok = (min_trough > 236) and (cmax < 907)
            
            penalty = compute_penalty(min_trough, cmax, min_trough_time)

            print(
                f"[CURRENT] AUC0-inf={auc:.3f}, "
                f"min_trough={min_trough:.3f}, Cmax={cmax:.3f}, "
                f"penalty={penalty:.3f}, OK={ok}"
            )

            rec = {
                "strategy_idx": strategy_counter,
                "n7": current_n7,
                "n14": current_n14,
                "n21": current_n21,
                "label": label,
                "log_id": log_id,
                "patient_id": patient_id,
                "AUC0_inf": auc,
                "min_trough": min_trough,
                "time_to_min_trough": min_trough_time,
                "max_trough": max_trough,
                "Cmax": cmax,
                "penalty": penalty,
                "OK": ok,
            }
            evaluated[key] = rec
            results.append(rec)

            # 收集时序数据（供 Figure5A_dara.R 使用）
            try:
                res_df = pd.read_csv(result_csv_path)
                rollout_df = pd.read_csv(ROLLOUT_PATH)
                res_id = (
                    res_df[res_df["ID"] == patient_id]
                    .copy()
                    .sort_values("time")
                )
                rollout_id = (
                    rollout_df[rollout_df["ID"] == patient_id]
                    .copy()
                    .sort_values("time")
                )
                merge_cols = ["ID", "time"]
                dose_cols = [c for c in ["ID", "time", "dose", "duration", "dose_time"]
                             if c in rollout_id.columns]
                ts = pd.merge(res_id, rollout_id[dose_cols], on=merge_cols, how="left")
                ts["strategy_idx"] = strategy_counter
                ts["label"] = label
                ts["log_id"] = log_id
                all_timeseries.append(ts)
            except Exception as e:
                print(f"[WARN] Failed to collect time-series data for strategy {strategy_counter}: {e}")

        current_penalty = evaluated[key]["penalty"]

        # 3.2 构造邻域候选 (n7, n14)，步长 ±2，保持 total_doses 不变
        neighbor_steps = [-1, 0, 1]
        neighbor_candidates = []
        for dn7 in neighbor_steps:
            for dn14 in neighbor_steps:
                if dn7 == 0 and dn14 == 0:
                    continue
                n7_new = current_n7 + dn7
                n14_new = current_n14 + dn14
                n21_new = total_doses - n7_new - n14_new
                if n7_new < 0 or n14_new < 0 or n21_new < 0:
                    continue
                neighbor_candidates.append((n7_new, n14_new, n21_new))

        if not neighbor_candidates:
            print("[INFO] 无可行邻域，停止搜索。")
            break

        best_neighbor = None
        best_neighbor_penalty = None

        # 3.3 评估所有邻域（未评估的才跑模型）
        for (n7_new, n14_new, n21_new) in neighbor_candidates:
            n_key = (n7_new, n14_new)
            if n_key in evaluated:
                pen = evaluated[n_key]["penalty"]
            else:
                strategy_counter += 1
                label = f"n7={n7_new+1}, n14={n14_new}, n21={n21_new}"
                dose_events = build_strategy(n7_new, n14_new, n21_new)

                print("\n--- 评估邻域策略:",
                      f"idx={strategy_counter}, {label} ---")

                generate_rollout_simulation_data_for_figure5a(
                    all_data_path=os.path.relpath(ALL_DATA_PATH, PROJECT_ROOT),
                    output_path=os.path.relpath(ROLLOUT_PATH, PROJECT_ROOT),
                    patient_id=patient_id,
                    dose_events=dose_events,
                )

                log_id = f"0126_fig5A_s{strategy_counter}"
                result_csv_path = run_finetune_one_strategy(log_id=log_id, device="cuda")

                id_auc_dict, id_max_trough_dict, id_min_trough_dict, id_min_trough_time_dict = extract_auc0_inf_from_result(result_csv_path)
                auc = id_auc_dict.get(float(patient_id), float("nan"))
                max_trough = id_max_trough_dict.get(float(patient_id), float("nan"))
                min_trough = id_min_trough_dict.get(float(patient_id), float("nan"))
                min_trough_time = id_min_trough_time_dict.get(float(patient_id), float("nan"))
                ok = (min_trough > 236) and (cmax < 907)
                pen = compute_penalty(min_trough, cmax, min_trough_time)

                print(
                    f"[NEIGHBOR] AUC0-inf={auc:.3f}, "
                    f"min_trough={min_trough:.3f}, Cmax={cmax:.3f}, "
                    f"penalty={pen:.3f}, OK={ok}"
                )

                rec_n = {
                    "strategy_idx": strategy_counter,
                    "n7": n7_new,
                    "n14": n14_new,
                    "n21": n21_new,
                    "label": label,
                    "log_id": log_id,
                    "patient_id": patient_id,
                    "AUC0_inf": auc,
                    "min_trough": min_trough,
                    "time_to_min_trough": min_trough_time,
                    "max_trough": max_trough,
                    "Cmax": cmax,
                    "penalty": pen,
                    "OK": ok,
                }
                evaluated[n_key] = rec_n
                results.append(rec_n)

                try:
                    res_df = pd.read_csv(result_csv_path)
                    rollout_df = pd.read_csv(ROLLOUT_PATH)
                    res_id = (
                        res_df[res_df["ID"] == patient_id]
                        .copy()
                        .sort_values("time")
                    )
                    rollout_id = (
                        rollout_df[rollout_df["ID"] == patient_id]
                        .copy()
                        .sort_values("time")
                    )
                    merge_cols = ["ID", "time"]
                    dose_cols = [c for c in ["ID", "time", "dose", "duration", "dose_time"]
                                 if c in rollout_id.columns]
                    ts = pd.merge(res_df, rollout_df[dose_cols], on=merge_cols, how="left")
                    ts["strategy_idx"] = strategy_counter
                    ts["label"] = label
                    ts["log_id"] = log_id
                    all_timeseries.append(ts)
                except Exception as e:
                    print(f"[WARN] Failed to collect time-series data for strategy {strategy_counter}: {e}")

            if best_neighbor_penalty is None or pen < best_neighbor_penalty:
                best_neighbor_penalty = pen
                best_neighbor = (n7_new, n14_new, n21_new)

        # 3.4 是否更新当前解（简单爬山：只接受更优解）
        if best_neighbor is None or best_neighbor_penalty is None:
            print("[INFO] 未找到可用邻域，停止搜索。")
            break

        if best_neighbor_penalty + 1e-6 < current_penalty:
            print(
                f"[UPDATE] penalty 从 {current_penalty:.3f} 降到 {best_neighbor_penalty:.3f}，"
                f"移动到 n7={best_neighbor[0]}, n14={best_neighbor[1]}, n21={best_neighbor[2]}"
            )
            current_n7, current_n14, current_n21 = best_neighbor
        else:
            print(
                f"[STOP] 所有邻域 penalty >= 当前 penalty ({current_penalty:.3f})，停止搜索。"
            )
            break

    # 4. 汇总保存
    out_df = pd.DataFrame(results)
    out_path = os.path.join(PROJECT_ROOT, "figure5A_strategy_search_results.csv")
    out_df.to_csv(out_path, index=False)
    print("\n" + "=" * 60)
    print(f"[DONE] Saved strategy search results to: {out_path}")
    print("=" * 60)

    # 5. 打印满足阈值的策略
    ok_df = out_df[out_df["OK"] == True]
    if not ok_df.empty:
        print("\n[OK STRATEGIES] (trough > 236 and cmax < 907)")
        print(ok_df[["strategy_idx", "label", "AUC0_inf", "min_trough", "time_to_min_trough", "Cmax", "log_id"]])
    else:
        print("\n[WARN] 在当前搜索范围内没有策略同时满足 trough > 236 且 cmax < 907。")

    # 6. 汇总保存所有策略的时序结果（预测浓度 + 给药信息）
    if all_timeseries:
        ts_df = pd.concat(all_timeseries, ignore_index=True)
        ts_path = os.path.join(PROJECT_ROOT, "figure5A_timeseries.csv")
        ts_df.to_csv(ts_path, index=False)
        print(f"[DONE] Saved time-series data for all strategies to: {ts_path}")


if __name__ == "__main__":
    main()

