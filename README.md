# Sim2Real-PK: Mechanically pre-trained deep learning for sparse clinical precision dosing

![Overview of Sim2Real-PK](./Overview%20of%20Sim2Real-PK.jpg)

Sim2Real-PK is an end-to-end workflow that:

1. Generates mechanistic PK synthetic trajectories for pretraining.
2. Pretrains a time-aware RNN world model (`main.py --task pretrain`).
3. Finetunes with residual adaptation under cross-validation (CV) (`finetune_linear.py` + `run_cv_*.sh`).
4. Uses the finetuned model for rollout / regimen simulation (`rollout.py` / `rollout_finetune.py`).

## Quick reproduce (ibru)

Run from `Sim2Real-PK/` (scripts use relative paths):

```bash
conda env create -f environment.yaml
conda activate vb

bash pretrain_ibru.sh
bash run_cv_ibru.sh
# optional
bash rollout_plot.sh
```

For daratumumab:

```bash
bash pretrain_dara.sh
bash run_cv_dara.sh
```

## Repository layout (main entry points)

* `pretrain_ibru.sh` / `pretrain_dara.sh`: synthetic-data generation + launch pretraining
* `run_cv_ibru.sh` / `run_cv_dara.sh`: cross-validation finetuning + evaluation
* `main.py`: unified entry for `--task pretrain` and `--task finetune`
* `finetune_linear.py`: finetuning entry used in the provided CV scripts
* `rollout.py`: rollout on a paired `(train-path, valid-path)` dataset format
* `rollout_finetune.py`: rollout on a single `--data-path` format
* `rollout_plot.sh`: a set of figure-oriented rollout commands (edit/select blocks you need)
* `data/<drug>/generate_*.py`: simulated data generation (dose covariates, PK simulation, skeleton data, CSV split)
* `configs/rnn_config.py`: RNN hyperparameter presets loaded automatically by `main.py/finetune_linear.py/rollout*.py`

## Environment

We provide `environment.yaml` for Conda environment `vb`:

```bash
conda env create -f environment.yaml
conda activate vb
```

Note: `pretrain_ibru.sh` also installs `seaborn` via `pip install seaborn`.

## End-to-end pipeline

### 1) Generate pretraining simulated data

The ibru pretraining script runs by default:

```bash
python data/ibru/generate_dose_cov.py --n_variable_dose 2000 --n_constant_dose 1000
python data/ibru/generate_PK.py
python data/ibru/generate_ske_data.py
```

These scripts output CSVs (default filenames) typically placed under:

* `data/<drug>/simulated_data/generate_dose_cov.csv`
* `data/<drug>/simulated_data/generate_PK.csv`
* `data/<drug>/simulated_data/generate_ske_data.csv`
* `data/<drug>/simulated_data/generate_ske_pk_cov.csv`
* `data/<drug>/simulated_data/generate_ske_train.csv` and `data/<drug>/simulated_data/generate_ske_valid.csv`

#### Customization point (your mentioned “first two codes”)

For a new drug / scenario, you typically need to customize:

* `data/<drug>/generate_dose_cov.py`: dosing schedule generation and dose-associated covariate combinations
* `data/<drug>/generate_PK.py`: mechanistic PK parameterization (ODE system & dose-to-concentration simulation)

After modification, make sure the train/valid CSVs produced by `generate_ske_data.py` match the `--train-path/--valid-path`
expected by `main.py --task pretrain`.

> Note: `generate_ske_data.py` supports `--out-train/--out-valid`. If you want different filenames, pass the matching flags
> or align the pretrain shell scripts.

### 2) Pretraining (`pretrain`)

Pretraining is launched by `main.py` with `--task pretrain`.

Core call (ibru, parameter-aligned with `pretrain_ibru.sh`):

```bash
python main.py \
  --model-size M \
  --task pretrain \
  --model-type RNN \
  --train-path data/ibru/simulated_data/generate_ske_train.csv \
  --valid-path data/ibru/simulated_data/generate_ske_valid.csv \
  --log-id 0115_pretrain_M_ibru_schedule \
  --train_mode schedule \
  --drug_name ibru \
  --train_seq_len -1 \
  --valid_seq_len -1 \
  --segment_len 64 \
  --warmup_len 10
```

#### Where hyperparameters come from

`main.py` loads presets from `configs/rnn_config.py` and overrides them with CLI arguments. Pretraining presets correspond to:

* `pretrain-RNN-XS`
* `pretrain-RNN-S`
* `pretrain-RNN-M`

Presets define (examples): `train_mode/train_seq_len/valid_seq_len/segment_len/warmup_len`,
optimizer-related `model_lr`, total `train_epochs`, logging/saving frequency, and module update policy
`update_obs/update_organ/update_list`.

### 3) Finetune + outer-loop cross-validation (`finetune`)

The CV scripts use `finetune_linear.py` to run the outer loop, and call `evaluate/evaluate_*.py` afterwards.

Example configuration in `run_cv_ibru.sh`:

* `OUTER_FOLDS=5`
* `MODEL_TYPE="RNN-residue"`
* `cmax_scale in {0.02, 0.5}`
* `--normalizer-path` and `--model-path` point to the pretrained outputs

Each outer fold runs a command like:

```bash
python finetune_linear.py \
  --model-type RNN-residue \
  --drug_name ibru \
  --task finetune \
  --log-id <FINAL_LOG_ID> \
  --train-path data/ibru/finetune_data/fivefold_cv/train_fold_<i>.csv \
  --valid-path data/ibru/finetune_data/fivefold_cv/valid_fold_<i>.csv \
  --normalizer-path <NORMALIZER_PATH> \
  --model-path <MODEL_PATH> \
  --base_pop_dim 2 \
  --device cuda \
  --train_epochs 301 \
  --model_lr 0.0005 \
  --high_dim_embed_dim 256 \
  --cmax_scale <...>
```

Then it calls:

* `python evaluate/evaluate_ibru.py --mode outer ...`

### 4) Rollout / regimen simulation

Rollout generates predicted trajectories and saves them under the run’s logger directory (notably `result/`).

* `rollout.py`: requires `--train-path` + `--valid-path`
* `rollout_finetune.py`: requires `--data-path`

`rollout_plot.sh` contains multiple figure-oriented rollout command blocks (dose change, covariate change, heatmap/simulation strategies, etc.).
Edit/select the blocks you need and run them.

## Outputs (what you will typically see)

Common output locations:

* `log/`
  * pretrained checkpoints: `log/pretrain/.../model/models_*.pth`
  * finetuned checkpoints: `log/finetune/.../model/models_*.pth`
  * tensorboard / csv training logs
* `log/.../result/`
  * rollout prediction CSVs (e.g. `predicted.csv`)

## Drug-specific adaptation checklist

1. Modify `data/<drug>/generate_dose_cov.py` (dosing schedules & dose-associated covariates).
2. Modify `data/<drug>/generate_PK.py` (mechanistic PK parameterization & ODE system).
3. Ensure `data/<drug>/simulated_data/` contains CSV filenames aligned with your `pretrain_*.sh`
   (`--train-path/--valid-path`).
4. If needed, pass `--out-train/--out-valid` in `generate_ske_data.py` to match file paths referenced by shell scripts.# Sim2Real-PK
