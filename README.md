# ising-mpi-openmp

A 2D Ising model simulation in C, parallelised with MPI and OpenMP. It is a
small teaching example of a hybrid code: one source file, about 160 lines,
with a correctness check and a scaling measurement you can rerun.

The program runs Metropolis Monte Carlo on an L x L square lattice with
periodic boundaries and prints energy, magnetisation, specific heat and
susceptibility for each temperature.

## Build

You need an MPI library and a C compiler with OpenMP.

```bash
make
```

On a cluster, load a compiler and an MPI module first. The module names depend
on the site.

On macOS, Apple clang has no OpenMP runtime of its own. I built with MPICH
5.0.2 and llvm-openmp 23.1.7 from conda-forge in an environment at `$ENV`:

```bash
MPICH_CC=clang make MPICC=$ENV/bin/mpicc OMPFLAGS="-Xclang -fopenmp" LDLIBS="-lomp -Wl,-rpath,$ENV/lib"
```

## Run

```bash
OMP_NUM_THREADS=4 mpiexec -n 2 ./ising 256 2.0 2.6 13 2000 10000
```

The arguments are, in order:

| Argument | Meaning |
|---|---|
| `L` | lattice size, even and divisible by the number of ranks |
| `Tmin`, `Tmax`, `nT` | temperature range and number of temperatures, in units of J/k_B |
| `ntherm` | sweeps discarded at each temperature before measuring |
| `nmeas` | measured sweeps at each temperature |
| `seed` | optional, default 1 |

Each output line holds T, energy per site, |m|, specific heat and
susceptibility. The last line, marked with `#`, gives the wall time and the
number of spin updates per nanosecond.

The lattice starts with all spins up and is carried from one temperature to
the next, so scan from low to high temperature.

## How it is parallelised

Sites are coloured like a checkerboard. Every neighbour of a black site is
white, so all black sites can be updated at once, then all white sites.

MPI cuts the lattice into horizontal slabs, one per rank. A rank keeps a ghost
row above and below its slab and swaps both with its neighbours after each
colour (`MPI_Sendrecv`). Totals for energy and magnetisation are summed with
`MPI_Allreduce`.

OpenMP shares the rows of a slab among threads with a `parallel for`. Two
threads never write to the same site, and the sites they read have the other
colour, so the loop needs no locks.

The random number for a site is a hash of the seed, the half-sweep number and
the global site index. It does not depend on which rank or thread performs the
update. The output is therefore identical for every combination of ranks and
threads, which makes a parallel bug show up as a changed digit.

## Check

```bash
make test
```

This runs two checks and takes a few seconds.

1. The output for L = 64 is compared between 1 rank with 1 thread and three
   other layouts (1 x 4, 2 x 2, 4 x 1). They must match exactly.
2. The energy for L = 128 is compared with Onsager's exact solution of the
   infinite lattice at T = 2.0 and T = 3.0, and the magnetisation at T = 2.0.

Result on 11 December 2026:

| T | Energy per site | Exact | \|m\| | Exact |
|---|---|---|---|---|
| 2.0 | -1.7457 | -1.7456 | 0.9116 | 0.9113 |
| 3.0 | -0.8172 | -0.8173 | | 0 |

## Scaling

```bash
./scaling.sh
```

```bash
python3 plot.py
```

`scaling.sh` runs 100 sweeps on a 4032 x 4032 lattice with different core
counts and writes `scaling.csv`. `plot.py` needs matplotlib and writes
`scaling.png`.

![Speedup against core count](scaling.png)

Measured on one Apple M6 machine with 12 cores, on 11 December 2026. Each
configuration ran twice and the table gives the faster run:

| Ranks | Threads | Seconds | Speedup |
|---|---|---|---|
| 1 | 1 | 6.20 | 1.00 |
| 1 | 2 | 3.33 | 1.86 |
| 1 | 4 | 1.92 | 3.23 |
| 1 | 8 | 1.05 | 5.87 |
| 1 | 12 | 1.00 | 6.18 |
| 2 | 1 | 3.18 | 1.95 |
| 4 | 1 | 1.81 | 3.42 |
| 8 | 1 | 1.03 | 6.03 |
| 12 | 1 | 0.91 | 6.79 |
| 6 | 2 | 0.94 | 6.57 |

The table lists 10 of the 14 runs in `scaling.csv`. The other two hybrid
layouts, 2 x 6 and 4 x 3, took 1.046 s and 0.954 s.

Read these numbers with two limits in mind. The 12 cores are of three
different speeds, so the speedup cannot reach 12 even for a perfect code. And
one other job was using about three cores during the measurement, so the
8-core and 12-core rows are lower bounds. At 4 cores the efficiency is
81 percent for OpenMP and 86 percent for MPI. The two runs differed by up to
18 percent. I have not yet measured this on a cluster node with identical
cores.

## SLURM

`job.slurm` is a hybrid job script with 4 ranks and 8 threads per rank. Set
the partition, account and modules for your cluster before submitting. I have
not run this script on a cluster yet.

```bash
sbatch job.slurm
```

## Limits

- The slabs are one-dimensional. With many ranks and a small lattice the ghost
  rows become a large share of the work.
- Single-spin Metropolis slows down close to the critical temperature
  (T = 2.269). A cluster algorithm would be the better method there.
- One hash is computed per site and half-sweep. A stream generator per thread
  would be faster but would make the output depend on the thread count.
