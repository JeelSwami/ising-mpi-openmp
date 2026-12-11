#!/bin/bash
# Strong scaling: fixed lattice, growing core count. Writes scaling.csv.
# Usage: ./scaling.sh [L] [sweeps]     (L must be divisible by every rank count)
set -euo pipefail
L=${1:-4032}
SWEEPS=${2:-100}
MPIEXEC=${MPIEXEC:-mpiexec}

echo "ranks,threads,seconds,updates_per_ns" > scaling.csv
run() {
    OMP_NUM_THREADS=$2 $MPIEXEC -n "$1" ./ising "$L" 2.269 2.269 1 0 "$SWEEPS" |
        sed -n 's/^# ranks=\([0-9]*\) threads=\([0-9]*\) L=[0-9]* seconds=\([0-9.]*\) updates_per_ns=\([0-9.]*\)$/\1,\2,\3,\4/p' |
        tee -a scaling.csv
}
for threads in 1 2 4 6 8 12; do run 1 "$threads"; done   # OpenMP only
for ranks in 2 4 6 8 12; do run "$ranks" 1; done         # MPI only
run 2 6; run 4 3; run 6 2                                 # hybrid, 12 cores
