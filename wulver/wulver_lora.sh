#!/bin/bash
#SBATCH --job-name=finbert-lora-r8
#SBATCH --output=wulver_%j.out
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --account=2026-spring-cs-669-jingli-ad2487
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00

module load Miniforge3/24.11.3-0
eval "$(conda shell.bash hook)"
conda activate finbert
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi
time python train_lora.py --mode lora --rank 8 --seed 42 --output_dir runs_wulver
