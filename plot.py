"""Plot speedup from scaling.csv to scaling.png. Needs matplotlib."""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open("scaling.csv"))]
base = next(r["seconds"] for r in rows if r["ranks"] == 1 and r["threads"] == 1)
openmp = [(r["threads"], base / r["seconds"]) for r in rows if r["ranks"] == 1]
mpi = [(1, 1.0)] + [(r["ranks"], base / r["seconds"]) for r in rows if r["threads"] == 1 and r["ranks"] > 1]
hybrid = [(r["ranks"] * r["threads"], base / r["seconds"]) for r in rows if r["ranks"] > 1 and r["threads"] > 1]

fig, ax = plt.subplots(figsize=(5.5, 4))
top = max(c for c, _ in openmp + mpi)
ax.plot([1, top], [1, top], color="0.6", linestyle="--", label="ideal")
ax.plot(*zip(*openmp), "o-", label="OpenMP threads, 1 rank")
ax.plot(*zip(*mpi), "s-", label="MPI ranks, 1 thread each")
if hybrid:
    ax.plot(*zip(*hybrid), "^", label="hybrid")
ax.set_xlabel("cores")
ax.set_ylabel("speedup over 1 core")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("scaling.png", dpi=160)
