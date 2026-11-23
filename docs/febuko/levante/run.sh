#!/bin/bash
#SBATCH --job-name=erfrun
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --account=bb1143
#SBATCH --output=run-%j.log
# runs erf_exec on one A100 in a run directory: sbatch -D <dir> run.sh inputs [overrides]
source /work/bb1143/b383021/GPUTests/ERF/levante/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
srun /work/bb1143/b383021/GPUTests/ERF/build-cuda/Exec/erf_exec "$@"
