"""Create the temperature-vs-metric figure used in the report and video."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config


def make_temperature_plot(corpus: pd.DataFrame | None = None, show_ci: bool = True) -> str:
    if corpus is None:
        corpus = pd.read_csv(config.CORPUS_METRICS_FILE)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
        }
    )
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    xs = corpus["temperature"]

    series = [
        ("BLEU", "bleu", "bleu_ci_low", "bleu_ci_high", "#1f77b4", "o"),
        ("chrF", "chrf", "chrf_ci_low", "chrf_ci_high", "#d62728", "s"),
        ("METEOR (x100)", "meteor", "meteor_ci_low", "meteor_ci_high", "#2ca02c", "^"),
    ]
    for label, col, lo, hi, color, marker in series:
        y = corpus[col] * (100 if col == "meteor" else 1)
        yerr = None
        if show_ci and lo in corpus and hi in corpus:
            yerr = [
                y - corpus[lo] * (100 if col == "meteor" else 1),
                corpus[hi] * (100 if col == "meteor" else 1) - y,
            ]
        ax.errorbar(
            xs,
            y,
            yerr=yerr,
            marker=marker,
            markersize=6,
            linewidth=1.8,
            capsize=3,
            color=color,
            label=label,
        )
        for x, yv in zip(xs, y):
            ax.annotate(f"{yv:.1f}", (x, yv), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8, color=color)

    ax.set_xlabel("Temperature")
    ax.set_ylabel("Score (0-100)")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{x:.1f}" for x in xs])
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="best")
    ax.set_title("EN->TR translation quality vs. sampling temperature", fontsize=11)
    fig.tight_layout()

    out = config.FIGURE_DIR / "metrics_vs_temperature.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    # Also save a small CSV of the plotted values for transparency.
    plot_df = corpus[["temperature", "bleu", "chrf", "meteor"]].copy()
    plot_df["meteor_x100"] = plot_df["meteor"] * 100
    plot_df.to_csv(config.RESULTS_DIR / "plot_values.csv", index=False)
    print(f"Saved {out}")
    return str(out)


if __name__ == "__main__":
    make_temperature_plot()
