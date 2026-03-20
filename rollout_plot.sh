# # Figure2B_dara
# python rollout.py \
#     --model-type RNN \
#     --model-size M \
#     --task rollout \
#     --obs-mode ven \
#     --log-id 0119_rollout_test_dara \
#     --train-path data/dara/simulated_data/generate_ske_train_test.csv \
#     --valid-path data/dara/simulated_data/generate_ske_valid_10000.csv \
#     --normalizer-path log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_dara_new_mode/model/normalizer.pkl \
#     --model-path log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_dara_new_mode/model/models_100.pth \
#     --drug_name dara

# # Figure2B_ibru
# python rollout.py \
#     --model-type RNN \
#     --model-size M \
#     --task rollout \
#     --obs-mode ven \
#     --log-id 0119_rollout_test_ibru \
#     --train-path data/ibru/simulated_data/generate_ske_train_test.csv \
#     --valid-path data/ibru/simulated_data/generate_ske_valid_10000.csv \
#     --normalizer-path log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_ibru_new_mode/model/normalizer.pkl \
#     --model-path log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_ibru_new_mode/model/models_100.pth \
#     --drug_name ibru

# # Figure2C_dara
# python rollout.py \
#     --model-type RNN \
#     --model-size M \
#     --task rollout \
#     --obs-mode ven \
#     --log-id 0119_rollout_test_dara_dose \
#     --train-path data/dara/simulated_data/generate_ske_train_test.csv \
#     --valid-path plot/figure2/C/dara_dose_escalate.csv \
#     --normalizer-path log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_dara_new_mode/model/normalizer.pkl \
#     --model-path log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_dara_new_mode/model/models_100.pth \
#     --drug_name dara

# # Figure2C_ibru
# python rollout.py \
#     --model-type RNN \
#     --model-size M \
#     --task rollout \
#     --obs-mode ven \
#     --log-id 0119_rollout_test_ibru_dose \
#     --train-path data/ibru/simulated_data/generate_ske_train_test.csv \
#     --valid-path plot/figure2/C/ibru_dose_escalate.csv \
#     --normalizer-path log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_ibru_new_mode/model/normalizer.pkl \
#     --model-path log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_ibru_new_mode/model/models_100.pth \
#     --drug_name ibru

# # Figure2D_dara
# python rollout.py \
#     --model-type RNN \
#     --model-size M \
#     --task rollout \
#     --obs-mode ven \
#     --log-id 0122_rollout_test_dara_cov \
#     --train-path data/dara/simulated_data/generate_ske_train_test.csv \
#     --valid-path plot/figure2/D/dara_covariate_vary.csv \
#     --normalizer-path log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_dara_new_mode/model/normalizer.pkl \
#     --model-path log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_dara_new_mode/model/models_100.pth \
#     --drug_name dara

# # Figure2D_ibru
# python rollout.py \
#     --model-type RNN \
#     --model-size M \
#     --task rollout \
#     --obs-mode ven \
#     --log-id 0122_rollout_test_ibru_cov \
#     --train-path data/ibru/simulated_data/generate_ske_train_test.csv \
#     --valid-path plot/figure2/D/ibru_covariate_vary.csv \
#     --normalizer-path log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_ibru_new_mode/model/normalizer.pkl \
#     --model-path log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_ibru_new_mode/model/models_100.pth \
#     --drug_name ibru

# #Figure3A_gof_data_ibru
# GPU_DEVICE="cuda"
# MODEL_TYPE="RNN-residue"
# DRUG="ibru"
# DATE="0119"
# log_id="${DATE}_${DRUG}_pop_highdim_256_cmax0.02_lr0.0005"
# python evaluate/evaluate_ibru.py \
#         --mode outer \
#         --date ${log_id} \
#         --drug_name ${DRUG} \
#         --folder_template "log/finetune/${MODEL_TYPE}-model_size=M-log_id=${log_id}_{i}" 

# # Figure3A_gof_data_dara
# GPU_DEVICE="cuda"
# MODEL_TYPE="RNN-residue"
# DRUG="dara"
# DATE="0119"
# log_id="${DATE}_${DRUG}_pop_highdim_256_cmax0.1_lr0.0005"
# python evaluate/evaluate_dara.py \
#         --mode outer \
#         --date ${log_id} \
#         --drug_name ${DRUG} \
#         --folder_template "log/finetune/${MODEL_TYPE}-model_size=M-log_id=${log_id}_{i}"

# ==================== Finetune 消融实验：population 输入维度 ====================
# 按 demographic → concomitant → lab1 → lab2 → lab3 → mpro → temp → tpmm → tpmm_chain 顺序
# 每次用对应 data_utils 覆盖 data/dara/data_utils.py，跑 finetune + evaluate，log_id 含 scenario
# source /opt/conda/etc/profile.d/conda.sh
# conda activate vb

# GPU_DEVICE="cuda"
# MODEL_TYPE="RNN-residue"
# DRUG="dara"
# DATE="0128"
# DATA_ROOT="data/${DRUG}/finetune_data/fivefold_cv"
# NORMALIZER_PATH="log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_${DRUG}_new_mode/model/normalizer.pkl"
# MODEL_PATH="log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_${DRUG}_new_mode/model/models_100.pth"

# lr=0.0005
# high_dim_embed=256
# cmax_scale=0.1

# BACKUP_DIR="data/dara/data_utils_backup"
# SCENARIOS=(important)
# # demographic lab3 temp mpro tpmm 
# for scenario in "${SCENARIOS[@]}"; do
#     echo "========================================================"
#     echo "Ablation scenario: ${scenario}"
#     echo "========================================================"

#     cp "${BACKUP_DIR}/data_utils_all_${scenario}.py" "data/dara/data_utils.py"

#     log_id="${DATE}_${DRUG}_pop_highdim_res_${scenario}"
#     # log_id="${DATE}_${DRUG}_pop_res"
#     outer_idx=3
#     echo "Processing Outer Fold: ${outer_idx}"
#     OUTER_TRAIN="${DATA_ROOT}/train_fold_${outer_idx}.csv"
#     OUTER_VALID="${DATA_ROOT}/valid_fold_${outer_idx}.csv"
#     FINAL_LOG_ID="${log_id}_${outer_idx}"

#     python finetune_linear.py \
#     --model-type ${MODEL_TYPE} \
#     --drug_name ${DRUG} \
#     --task finetune \
#     --log-id "${FINAL_LOG_ID}" \
#     --train-path "${OUTER_TRAIN}" \
#     --valid-path "${OUTER_VALID}" \
#     --normalizer-path "${NORMALIZER_PATH}" \
#     --model-path "${MODEL_PATH}" \
#     --base_pop_dim 4 \
#     --device ${GPU_DEVICE} \
#     --train_epochs 301 \
#     --save_interval 5 \
#     --output-epoch -1 \
#     --model_lr ${lr} \
#     --high_dim_embed_dim ${high_dim_embed} \
#     --cmax_scale ${cmax_scale} 
#     # \
#     # > /dev/null 2>&1


#     python evaluate/evaluate_dara.py \
#     --mode ablation \
#     --date ${log_id} \
#     --drug_name ${DRUG} \
#     --folder_template "log/finetune/${MODEL_TYPE}-model_size=M-log_id=${log_id}_{i}"
# done
# cp "${BACKUP_DIR}/data_utils.py" "data/dara/data_utils.py"


# Figure 4B  pretrain-ablation 
# num=(60 80 100)
# for train_num in "${num[@]}"; do
#     log_id="${DATE}_${DRUG}_pop_res_trainset_${train_num}"
#     outer_idx=3
#     echo "Processing Outer Fold: ${outer_idx}"
#     OUTER_TRAIN="${DATA_ROOT}/train_fold_${outer_idx}_${train_num}.csv"
#     OUTER_VALID="${DATA_ROOT}/valid_fold_${outer_idx}.csv"
#     FINAL_LOG_ID="${log_id}_${outer_idx}"
#     python finetune_linear.py \
#         --model-type ${MODEL_TYPE} \
#         --drug_name ${DRUG} \
#         --task finetune \
#         --log-id "${FINAL_LOG_ID}" \
#         --train-path "${OUTER_TRAIN}" \
#         --valid-path "${OUTER_VALID}" \
#         --normalizer-path "${NORMALIZER_PATH}" \
#         --model-path "${MODEL_PATH}" \
#         --base_pop_dim 4 \
#         --device ${GPU_DEVICE} \
#         --train_epochs 301 \
#         --save_interval 5 \
#         --output-epoch -1 \
#         --model_lr ${lr} \
#         --high_dim_embed_dim ${high_dim_embed} \
#         --cmax_scale ${cmax_scale} 
#         # \
#         # > /dev/null 2>&1


#     python evaluate/evaluate_dara.py \
#         --mode ablation \
#         --date ${log_id} \
#         --drug_name ${DRUG} \
#         --folder_template "log/finetune/${MODEL_TYPE}-model_size=M-log_id=${log_id}_{i}"
# done

# Figure4D_heatmap
# python rollout_finetune.py \
#         --model-type RNN-residue \
#         --drug_name dara \
#         --task rollout \
#         --log-id 0129_highdim_heatmap_test \
#         --data-path  data/dara/simulated_data/rollout_simulation_random_sample.csv \
#         --normalizer-path log/finetune/RNN-residue-model_size=M-log_id=0130_dara_save_model_4/model/normalizer.pkl \
#         --model-path log/finetune/RNN-residue-model_size=M-log_id=0130_dara_save_model_4/model/models_300.pth \
#         --device cuda 


#Figure5B_pop simul
# python rollout_finetune.py \
#         --model-type RNN-residue \
#         --drug_name dara \
#         --task rollout \
#         --log-id 0129_rollout_test_dara_pop_simulation \
#         --data-path data/dara/simulated_data/rollout_simulation_data_nonigg.csv \
#         --normalizer-path log/finetune/RNN-residue-model_size=M-log_id=0130_dara_save_model_4/model/normalizer.pkl \
#         --model-path log/finetune/RNN-residue-model_size=M-log_id=0130_dara_save_model_4/model/models_300.pth \
#         --device cuda 

# python rollout.py \
#     --model-type RNN \
#     --model-size M \
#     --task rollout \
#     --obs-mode ven \
#     --log-id 0129_rollout_test_dara_pop_simulation_pretrain \
#     --train-path data/dara/finetune_data/all_data.csv \
#     --valid-path data/dara/simulated_data/rollout_simulation_data_nonigg.csv \
#     --normalizer-path log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_dara_new_mode/model/normalizer.pkl \
#     --model-path log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_dara_new_mode/model/models_100.pth \
#     --drug_name dara \
#     --train_epochs 1
