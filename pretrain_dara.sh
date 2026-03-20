#!/bin/bash
source /opt/conda/etc/profile.d/conda.sh
conda activate vb
python main.py\
    --model-size M \
    --train-path data/dara/simulated_data/generate_ske_train.csv \
    --valid-path data/dara/simulated_data/generate_ske_valid.csv \
    --log-id 0121_pretrain_M_dara_schedule\
    --train_mode schedule\
    --drug_name dara\
    --train_seq_len -1\
    --valid_seq_len -1\
    --segment_len 64\
    --warmup_len 10
