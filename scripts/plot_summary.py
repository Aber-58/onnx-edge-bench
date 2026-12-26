#!/usr/bin/env python3
"""Draws docs/cpu_vs_nnapi.png from results/summary.csv."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
CPU, NNAPI, TEXT, MUTED = "#2a6fb0", "#d9822b", "#1f2328", "#59636e"

with open(ROOT / "results" / "summary.csv", newline="") as f:
    rows = list(csv.DictReader(f))

fig, ax = plt.subplots(figsize=(8, 3.9), dpi=170)
height = 0.38
for y, row in enumerate(rows):
    cpu, nnapi = float(row["cpu_ms"]), float(row["nnapi_ms"])
    ax.barh(y - height / 2, cpu, height, color=CPU, label="CPU" if y == 0 else None)
    ax.barh(y + height / 2, nnapi, height, color=NNAPI, label="NNAPI" if y == 0 else None)
    share = f"{float(row['nnapi_node_share']):.0%} of nodes on NNAPI"
    ax.text(cpu + 6, y - height / 2, f"{cpu:.1f}", va="center", fontsize=9, color=TEXT)
    ax.text(nnapi + 6, y + height / 2, f"{nnapi:.1f}   ({share})", va="center", fontsize=9, color=TEXT)

ax.set_yticks(range(len(rows)), [f"{r['model']}\n{r['quantization']}" for r in rows], fontsize=9, color=TEXT)
ax.invert_yaxis()
ax.set_xlim(0, 760)
ax.set_xlabel("mean latency in ms, 20 runs, lower is better", fontsize=9, color=MUTED)
ax.tick_params(axis="x", labelsize=8, colors=MUTED)
ax.tick_params(axis="y", length=0)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.tight_layout()
fig.savefig(ROOT / "docs" / "cpu_vs_nnapi.png")
