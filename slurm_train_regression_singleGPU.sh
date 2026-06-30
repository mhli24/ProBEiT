#!/bin/bash

#SBATCH --job-name=reg_ft_1gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=reg_ft_1gpu_%j.out
#SBATCH --error=reg_ft_1gpu_%j.err

eval "$(conda shell.bash hook)"
conda activate pb
wandb disabled

# Submit this script from the repository root so the relative paths below resolve correctly.

# Base ESM-2 (150M) model. Either a HuggingFace Hub id (auto-downloaded) or a local directory path.
#   Hub id (default): facebook/esm2_t30_150M_UR50D
#   Local example:    /path/to/your/esm2_150M
export ESM_MODEL=facebook/esm2_t30_150M_UR50D

# Regression task. Switch to the Stability split by changing data/Thermostability -> data/Stability.
LR=2e-5
HOST_NODE_ADDR=22456
export MASTER_PORT=22456
CUDA_LAUNCH_BLOCKING=1
# train.py initializes a torch.distributed process group at import time, so it must be launched
# with torchrun even on a single GPU (a plain `python model/train.py` would fail).
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nnodes=1 --nproc_per_node=1 --rdzv_endpoint=$HOST_NODE_ADDR model/train.py \
    --dataset_path data/Thermostability/train.json \
    --validset_path data/Thermostability/valid.json \
    --testset_path data/Thermostability/test.json \
    --model_path model/model_parameters/model.pth \
    --task regression \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --num_train_epochs 32 \
    --logging_steps 10 \
    --save_strategy "epoch" \
    --evaluation_strategy "epoch" \
    --metric_for_best_model "spearmanr" \
    --save_total_limit 1 \
    --learning_rate $LR \
    --load_best_model_at_end true \
    --greater_is_better true \
    --remove_unused_columns false \
    --output_dir output_ft/Thermostability_singleGPU \
    --weight_decay 0.001 \
    --init_seed 20240808 \
    --seed 20240808
