#!/bin/bash
# Hybrid job: 4 MPI ranks with 8 OpenMP threads each on one node.
# Partition, account and module names differ between clusters. Set them for yours.
#SBATCH --job-name=ising
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --time=00:10:00
#SBATCH --output=ising-%j.out
##SBATCH --partition=<partition>
##SBATCH --account=<account>

# module load <compiler> <mpi>

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PLACES=cores
export OMP_PROC_BIND=close

# L=4032, one temperature near Tc, 1000 thermalisation and 5000 measured sweeps
srun --cpus-per-task="$SLURM_CPUS_PER_TASK" ./ising 4032 2.269 2.269 1 1000 5000
