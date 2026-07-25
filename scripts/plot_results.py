#!/usr/bin/env python3
"""Plots onnx-bench's results.csv as a provider-vs-provider bar chart.

Usage:
    python3 scripts/plot_results.py results.csv [--out chart.png] [--model NAME]

For each model in the CSV, draws one bar per execution provider (CPU / CUDA /
NNAPI) showing mean latency with stddev error bars, so a single
`--provider cpu` then `--provider nnapi` run pair (appended to the same CSV,
per the README workflow) shows up side by side. If a (model, provider) pair
has multiple rows (repeated runs), the most recent one is used.
"""

import argparse
import csv
import sys
from collections import OrderedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Fixed categorical colors (validated colorblind-safe order, slots 1/2/3 of
# the standard palette) -- assigned by provider identity, never re-cycled.
PROVIDER_COLORS = {
    "cpu": "#2a78d6",    # blue
    "cuda": "#eb6834",   # orange
    "nnapi": "#1baf7a",  # aqua
}
PROVIDER_ORDER = ["cpu", "cuda", "nnapi"]


def load_latest_rows(csv_path):
    """Returns {model: {provider: row_dict}}, keeping the latest row per pair."""
    by_model = OrderedDict()
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            model = row["model"]
            provider = row["provider"]
            by_model.setdefault(model, {})[provider] = row  # later rows overwrite
    return by_model


def plot(by_model, out_path, model_filter=None):
    models = [m for m in by_model if model_filter is None or model_filter in m]
    if not models:
        print("no matching rows in CSV", file=sys.stderr)
        sys.exit(1)

    fig, ax = plt.subplots(figsize=(max(6, 2.5 * len(models)), 5), dpi=150)
    ax.set_facecolor("#fcfcfb")
    fig.patch.set_facecolor("#fcfcfb")

    bar_width = 0.8 / len(PROVIDER_ORDER)
    group_positions = range(len(models))

    for i, provider in enumerate(PROVIDER_ORDER):
        xs, means, errs, labels_present = [], [], [], False
        for gi, model in enumerate(models):
            row = by_model[model].get(provider)
            if row is None:
                continue
            xs.append(gi + i * bar_width)
            means.append(float(row["mean_ms"]))
            errs.append(float(row["stddev_ms"]))
            labels_present = True
        if not labels_present:
            continue
        bars = ax.bar(
            xs, means, width=bar_width * 0.9,
            yerr=errs, capsize=3,
            color=PROVIDER_COLORS.get(provider, "#8a8a8a"),
            label=provider,
            edgecolor="none",
        )
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                     f"{m:.1f}", ha="center", va="bottom",
                     fontsize=8, color="#0b0b0b")

    ax.set_xticks([gi + bar_width for gi in group_positions])
    ax.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("mean latency (ms)", color="#0b0b0b")
    ax.set_title("onnx-bench: provider comparison", color="#0b0b0b")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c3c2b7")
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors="#52514e")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_path)
    print(f"wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--out", default="onnx_bench_comparison.png")
    parser.add_argument("--model", default=None, help="only plot models whose name contains this substring")
    args = parser.parse_args()

    by_model = load_latest_rows(args.csv_path)
    plot(by_model, args.out, args.model)


if __name__ == "__main__":
    main()
