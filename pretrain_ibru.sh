#!/bin/bash
source /opt/conda/etc/profile.d/conda.sh
conda activate vb
pip install seaborn
python data/ibru/generate_dose_cov.py --n_variable_dose 2000 --n_constant_dose 1000
python data/ibru/generate_PK.py
python data/ibru/generate_ske_data.py
python main.py\
    --model-size M \
    --train-path data/ibru/simulated_data/generate_ske_train.csv \
    --valid-path data/ibru/simulated_data/generate_ske_valid.csv \
    --log-id 0115_pretrain_M_ibru_schedule \
    --train_mode schedule \
    --drug_name ibru\
    --train_seq_len -1\
    --valid_seq_len -1\
    --segment_len 64\
    --warmup_len 10