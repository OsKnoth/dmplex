#!/bin/bash
#SBATCH --job-name=febpy
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --time=00:15:00
#SBATCH --account=bb1143
#SBATCH --output=/work/bb1143/b383021/GPUTests/ERF/FEBUKO/py-%j.log
# runs a python script of the FEBUKO case directory: sbatch pyjob.sh script.py
cd /work/bb1143/b383021/GPUTests/ERF/FEBUKO
module load python3
python3 "$@"
