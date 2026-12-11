"""Two checks on ./ising. Needs only the Python standard library.

1. The output is identical for different rank and thread counts.
2. Energy and magnetisation agree with Onsager's exact solution.

Set MPIEXEC if the launcher is not called mpiexec.
"""
import math
import os
import shlex
import subprocess
import sys

MPIEXEC = shlex.split(os.environ.get("MPIEXEC", "mpiexec"))


def run(ranks, threads, *args):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    cmd = MPIEXEC + ["-n", str(ranks), "./ising", *map(str, args)]
    out = subprocess.run(cmd, env=env, check=True, capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if not line.startswith("#")]


def onsager(T):
    """Exact energy per site and spontaneous magnetisation of the infinite lattice."""
    b = 1 / T
    k = 2 * math.sinh(2 * b) / math.cosh(2 * b) ** 2
    a, g = 1.0, math.sqrt(1 - k * k)  # K(k) = pi / (2 agm(1, sqrt(1 - k^2)))
    while abs(a - g) > 1e-15:
        a, g = (a + g) / 2, math.sqrt(a * g)
    K = math.pi / (2 * a)
    e = -(1 + 2 / math.pi * (2 * math.tanh(2 * b) ** 2 - 1) * K) / math.tanh(2 * b)
    tc = 2 / math.log(1 + math.sqrt(2))
    m = (1 - math.sinh(2 * b) ** -4) ** 0.125 if T < tc else 0.0
    return e, m


failed = False

print("1. same output for every rank and thread count (L=64, 4 temperatures)")
reference = run(1, 1, 64, 2.0, 2.6, 4, 200, 500)
for ranks, threads in [(1, 4), (2, 2), (4, 1)]:
    same = run(ranks, threads, 64, 2.0, 2.6, 4, 200, 500) == reference
    failed |= not same
    print(f"   {ranks} ranks x {threads} threads: {'identical' if same else 'DIFFERENT'}")

print("2. Onsager's exact solution (L=128, 2000 + 10000 sweeps, tolerance 0.005)")
for T in (2.0, 3.0):
    _, e, m, _, _ = map(float, run(2, 2, 128, T, T, 1, 2000, 10000)[0].split())
    e0, m0 = onsager(T)
    ok = abs(e - e0) < 0.005 and (T > 2.5 or abs(m - m0) < 0.005)
    failed |= not ok
    line = f"   T={T}: energy {e:.4f} (exact {e0:.4f})"
    if T < 2.5:
        line += f", |m| {m:.4f} (exact {m0:.4f})"
    print(line, "ok" if ok else "FAILED")

sys.exit(failed)
