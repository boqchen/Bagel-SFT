#!/bin/bash -l
#SBATCH --job-name="sft-bagel"
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --partition=normal
#SBATCH --cpus-per-task=64
#SBATCH --environment=bagel
#SBATCH --account=a163
#SBATCH --time=12:00:00
#SBATCH --output=./logs_slurm/log_%j.log
#SBATCH --error=./logs_slurm/error_%j.log

set -euo pipefail

# ---- Paths ----
REPO_DIR=/users/bchen/BAGEL
MODEL_PATH=/users/bchen/BAGEL/models/BAGEL-7B-MoT

# ---- Cluster-derived settings ----
NNODES=${SLURM_NNODES}
GPUS_PER_NODE=${SLURM_GPUS_ON_NODE:-4}
WORLD_SIZE=$((GPUS_PER_NODE * NNODES))
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$((10000 + (10#$SLURM_JOBID % 50000)))

echo "[INFO] nnodes=$NNODES gpus_per_node=$GPUS_PER_NODE world_size=$WORLD_SIZE"
echo "[INFO] master_addr=$MASTER_ADDR master_port=$MASTER_PORT"

# ---- Launch on each node ----
srun --ntasks-per-node=1 --nodes="$NNODES" --chdir="$REPO_DIR" bash -lc '
  # Activate your venv (Torch 2.5.1 installed here)
  source /capstor/store/cscs/swissai/a163/shared/envs/bagel-shared/bin/activate
  # Source wandb.env if it exists, otherwise skip
  if [ -f /capstor/scratch/cscs/bchen/wandb.env ]; then
    source /capstor/scratch/cscs/bchen/wandb.env
  else
    echo "[WARNING] wandb.env file not found, continuing without it"
  fi

  # Prefer venv Torch libs; avoid mixing with container Torch/TensorRT
  export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.10/site-packages/torch/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
  export PYTHONNOUSERSITE=1
  # Only add the project root to PYTHONPATH (so "from data..." works)
  export PYTHONPATH="'"$REPO_DIR"'"

  # ---- W&B config ----
  export WANDB_DIR=/capstor/scratch/cscs/bchen/wandb
  mkdir -p "$WANDB_DIR"
  # If you set WANDB_API_KEY in your environment, we go online.
  # Otherwise default to offline so there is no interactive prompt.
  if [ -z "${WANDB_API_KEY:-}" ]; then
    export WANDB_MODE=offline
    echo "[INFO] W&B: offline mode (no WANDB_API_KEY found)."
  else
    export WANDB_START_METHOD=thread
    export WANDB_ENTITY=bochen
    echo "[INFO] W&B: online mode (API key provided)."
  fi

  # Usual runtime knobs
  export CUDA_DEVICE_MAX_CONNECTIONS=1
  export NCCL_DEBUG=WARN
  export OMP_NUM_THREADS=1
  export PYTHONUNBUFFERED=1

  # ---- Launch training ----
  torchrun \
    --nnodes='"$NNODES"' \
    --node_rank=$SLURM_NODEID \
    --nproc_per_node='"$GPUS_PER_NODE"' \
    --master_addr='"$MASTER_ADDR"' \
    --master_port='"$MASTER_PORT"' \
    --module train.pretrain_unified_navit \
      --dataset_config_file ./data/configs/example.yaml \
      --model_path '"$MODEL_PATH"' \
      --layer_module Qwen2MoTDecoderLayer \
      --max_latent_size 64 \
      --resume_from '"$MODEL_PATH"' \
      --finetune_from_hf True \
      --auto_resume False \
      --resume_model_only True \
      --finetune_from_ema True \
      --log_every 1 \
      --lr 2e-5 \
      --num_worker 1 \
      --expected_num_tokens 10240 \
      --max_num_tokens 11520 \
      --max_num_tokens_per_sample 10240 \
      --save_every 10000 \
      --total_steps 10005 \
      --visual_und False \
      --num_shard 4 \
      --wandb_project bagel-sft \
      --wandb_name $SLURM_JOB_ID \
      --wandb_offline 
'