# Levante GPU environment for ERF: gcc 11.2 host, OpenMPI 4.1.2, CUDA 12.5 from NVHPC 24.7
module load gcc/11.2.0-gcc-11.2.0
module load openmpi/4.1.2-gcc-11.2.0
module load nvhpc/24.7-gcc-11.2.0
module load cmake/3.31.12-gcc-13.4.0
NV=/sw/spack-levante/nvhpc-24.7-py26uc/Linux_x86_64/24.7
export CUDA_HOME=$NV/cuda/12.5
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$NV/math_libs/12.5/lib64:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export CPATH=$NV/math_libs/12.5/include:$CPATH
export LIBRARY_PATH=$NV/math_libs/12.5/lib64:$LIBRARY_PATH
