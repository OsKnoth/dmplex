#!/bin/bash
#SBATCH --job-name=erfbuild
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:30:00
#SBATCH --account=bb1143
#SBATCH --output=/work/bb1143/b383021/GPUTests/ERF/levante/build-%j.log
# ERF CUDA build for A100 (sm_80), MPI, FFT
cd /work/bb1143/b383021/GPUTests/ERF
source levante/env.sh
module list 2>&1
nvcc --version | tail -2
cmake -DCMAKE_BUILD_TYPE=Release -DERF_DIM=3   -DERF_ENABLE_MPI=ON -DERF_ENABLE_CUDA=ON -DAMReX_CUDA_ARCH=8.0   -DERF_ENABLE_FFT=ON -DERF_ENABLE_TESTS=OFF -DERF_ENABLE_DOCUMENTATION=OFF   -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++   -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc -DCUDAToolkit_ROOT=$CUDA_HOME   -DCMAKE_LIBRARY_PATH=$NV/math_libs/12.5/lib64 -DCMAKE_INCLUDE_PATH=$NV/math_libs/12.5/include   -B build-cuda -S . 2>&1 | tail -40 && cmake --build build-cuda -j 32 2>&1 | grep -E "error|Error|warning: .*deprecated|Linking|Built target" | head -60
ls -la build-cuda/Exec/erf_exec* build-cuda/erf_exec* 2>/dev/null
find build-cuda -maxdepth 3 -name "erf_exec*" -type f
