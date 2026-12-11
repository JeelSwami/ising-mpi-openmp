/*
 * 2D Ising model, checkerboard Metropolis, hybrid MPI + OpenMP.
 *
 * The L x L lattice is cut into horizontal slabs, one per MPI rank. Each rank
 * keeps one ghost row above and below its slab and swaps them with its two
 * neighbours after every half-sweep. Inside a slab the rows are shared among
 * OpenMP threads.
 *
 * Sites are coloured like a checkerboard. All neighbours of a black site are
 * white, so every site of one colour can be updated at the same time.
 *
 * The random number for a site is a hash of (seed, half-sweep, global site
 * index). It does not depend on which rank or thread does the update, so the
 * output is the same for every rank and thread count.
 *
 * Usage: ising L Tmin Tmax nT ntherm nmeas [seed]
 */
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline uint64_t mix(uint64_t x)
{
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* uniform number in [0, 1) for one site in one half-sweep */
static inline double uniform(uint64_t key, uint64_t site)
{
    return (mix(key + site * 0xD1B54A32D192ED03ULL) >> 11) * 0x1.0p-53;
}

static int L, nloc, up, down;
static int64_t off;     /* global index of the first local row */
static int8_t *s;       /* (nloc + 2) x L spins, rows 0 and nloc + 1 are ghosts */

static void exchange_ghost_rows(void)
{
    MPI_Sendrecv(s + L, L, MPI_INT8_T, up, 0,
                 s + (size_t)(nloc + 1) * L, L, MPI_INT8_T, down, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(s + (size_t)nloc * L, L, MPI_INT8_T, down, 1,
                 s, L, MPI_INT8_T, up, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

/* update all sites of one colour; w[dE] is the acceptance probability */
static void half_sweep(int colour, uint64_t key, const double *w)
{
    #pragma omp parallel for schedule(static)
    for (int i = 1; i <= nloc; i++) {
        int64_t g = off + i - 1;
        int8_t *row = s + (size_t)i * L, *above = row - L, *below = row + L;
        for (int j = (int)((g + colour) & 1); j < L; j += 2) {
            int left = j ? j - 1 : L - 1, right = j + 1 < L ? j + 1 : 0;
            int dE = 2 * row[j] * (above[j] + below[j] + row[left] + row[right]);
            if (dE <= 0 || uniform(key, (uint64_t)(g * L + j)) < w[dE])
                row[j] = (int8_t)-row[j];
        }
    }
    exchange_ghost_rows();
}

/* total energy and magnetisation of the whole lattice, as exact integers */
static void measure(long long *energy, long long *magnetisation)
{
    long long e = 0, m = 0;
    #pragma omp parallel for schedule(static) reduction(+ : e, m)
    for (int i = 1; i <= nloc; i++) {
        int8_t *row = s + (size_t)i * L, *below = row + L;
        for (int j = 0; j < L; j++) {
            int right = j + 1 < L ? j + 1 : 0;
            e -= row[j] * (row[right] + below[j]);
            m += row[j];
        }
    }
    long long local[2] = {e, m}, global[2];
    MPI_Allreduce(local, global, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    *energy = global[0];
    *magnetisation = global[1];
}

int main(int argc, char **argv)
{
    int provided, rank, nranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    if (argc < 7) {
        if (rank == 0)
            fprintf(stderr, "usage: %s L Tmin Tmax nT ntherm nmeas [seed]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    L = atoi(argv[1]);
    double tmin = atof(argv[2]), tmax = atof(argv[3]);
    int nT = atoi(argv[4]), ntherm = atoi(argv[5]), nmeas = atoi(argv[6]);
    uint64_t seed = argc > 7 ? strtoull(argv[7], NULL, 10) : 1;

    if (L < 2 || L % 2 || L % nranks) {
        if (rank == 0)
            fprintf(stderr, "L must be even and divisible by the number of ranks\n");
        MPI_Finalize();
        return 1;
    }

    nloc = L / nranks;
    off = (int64_t)rank * nloc;
    up = (rank + nranks - 1) % nranks;
    down = (rank + 1) % nranks;
    s = malloc((size_t)(nloc + 2) * L);
    for (size_t k = 0; k < (size_t)(nloc + 2) * L; k++)
        s[k] = 1;

    const double n = (double)L * L;
    uint64_t step = 0;
    double seconds = 0;
    if (rank == 0)
        printf("# T  energy/site  |m|  specific_heat  susceptibility\n");

    for (int t = 0; t < nT; t++) {
        double T = nT > 1 ? tmin + (tmax - tmin) * t / (nT - 1) : tmin;
        double w[9] = {0};
        w[4] = exp(-4 / T);
        w[8] = exp(-8 / T);
        double se = 0, see = 0, sm = 0, smm = 0;

        double t0 = MPI_Wtime();
        for (int sweep = 0; sweep < ntherm + nmeas; sweep++) {
            for (int colour = 0; colour < 2; colour++)
                half_sweep(colour, mix(seed + ++step * 0x9E3779B97F4A7C15ULL), w);
            if (sweep >= ntherm) {
                long long E, M;
                measure(&E, &M);
                double e = E / n, m = fabs(M / n);
                se += e; see += e * e; sm += m; smm += m * m;
            }
        }
        seconds += MPI_Wtime() - t0;

        if (rank == 0 && nmeas > 0) {
            double e = se / nmeas, m = sm / nmeas;
            printf("%.6f %.10f %.10f %.10f %.10f\n", T, e, m,
                   n * (see / nmeas - e * e) / (T * T),
                   n * (smm / nmeas - m * m) / T);
        }
    }

    if (rank == 0) {
        double updates = n * nT * (double)(ntherm + nmeas);
        printf("# ranks=%d threads=%d L=%d seconds=%.3f updates_per_ns=%.4f\n",
               nranks, omp_get_max_threads(), L, seconds, updates / seconds * 1e-9);
    }
    free(s);
    MPI_Finalize();
    return 0;
}
