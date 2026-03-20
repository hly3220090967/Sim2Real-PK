#!/bin/bash
source /opt/conda/etc/profile.d/conda.sh
conda activate vb
# ================= 配置区域 =================
OUTER_FOLDS=5
GPU_DEVICE="cuda"
MODEL_TYPE="RNN-residue"
DRUG="dara"
DATE="0130"
# 你的数据根目录
DATA_ROOT="data/${DRUG}/finetune_data/fivefold_cv"
# 预训练模型路径 (保持不变)
NORMALIZER_PATH="log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_${DRUG}_new_mode/model/normalizer.pkl"
MODEL_PATH="log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_${DRUG}_new_mode/model/models_100.pth"

# ===========================================
lr=0.0005
high_dim_embed=256
cmax_scale=0.1
log_id="${DATE}_${DRUG}_save_model"
for outer_idx in $(seq 0 $((OUTER_FOLDS - 1))); do
        echo "========================================================"
        echo "Processing Outer Fold: ${outer_idx}"
        echo "========================================================"

        OUTER_TRAIN="${DATA_ROOT}/train_fold_${outer_idx}.csv"
        OUTER_VALID="${DATA_ROOT}/valid_fold_${outer_idx}.csv"

        # 4. 使用最佳5个epoch跑最终的外层 Fold
        FINAL_LOG_ID="${log_id}_${outer_idx}"

        echo "[Outer CV] Training on outer fold..."
        python finetune_linear.py \
                --model-type ${MODEL_TYPE} \
                --drug_name ${DRUG} \
                --task finetune \
                --log-id "${FINAL_LOG_ID}" \
                --train-path "${OUTER_TRAIN}" \
                --valid-path "${OUTER_VALID}" \
                --normalizer-path "${NORMALIZER_PATH}" \
                --model-path "${MODEL_PATH}" \
                --base_pop_dim 4 \
                --device ${GPU_DEVICE} \
                --train_epochs 301 \
                --save_interval 5 \
                --output-epoch -1 \
                --model_lr ${lr} \
                --high_dim_embed_dim ${high_dim_embed} \
                --cmax_scale ${cmax_scale} \
                > /dev/null 2>&1

done

python evaluate/evaluate_dara.py \
        --mode outer \
        --date ${log_id}_newcmax \
        --drug_name ${DRUG} \
        --folder_template "log/finetune/${MODEL_TYPE}-model_size=M-log_id=${log_id}_{i}"
