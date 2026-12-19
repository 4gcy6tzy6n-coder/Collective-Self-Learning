"""H8 paired differences, with separate interaction and utility cohorts."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t


def plot_h8(json_path: str, out_path: str, extension=None) -> None:
    base = json.loads(Path(json_path).read_text())
    extra = json.loads(Path(extension).read_text())["scales"] if extension else {}
    dims = sorted(base["scales"], key=int)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), dpi=180, sharey=True)
    fig.suptitle("MQAR    |    Paired changes in interaction and test utility", weight="bold")
    titles = ["(a)  M2–M4 interaction", "(b)  M2 + M4 utility", "(c)  All-six utility"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", fontsize=11)
        ax.axhline(0, color="#4e6273", lw=1)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("MetaPhase 3.0 − MetaPhase 2.0")
    labels = [[], [], []]
    for i, width in enumerate(dims):
        regimes = base["scales"][width]["regimes"]
        diffs = {}
        for mask in ("000000", "010000", "000100", "010100", "111111"):
            a, b = [np.array(regimes[r]["masks"][mask]["utility"]["values"])
                    for r in ("mp2_coupled", "mp3_ei_diff")]
            diffs[mask] = b - a
            if width in extra and mask in ("010100", "111111"):
                ext = extra[width]["masks"][mask]
                n = len(a)
                if (ext["seeds"][:n] != base["seeds"] or ext["mp2_values"][:n] != a.tolist()
                        or ext["mp3_values"][:n] != b.tolist()):
                    raise ValueError(f"Unmatched base cohort for width {width}, mask {mask}")
        interaction = diffs["010100"] - diffs["010000"] - diffs["000100"] + diffs["000000"]
        if width in extra:
            for mask in ("010100", "111111"):
                ext = extra[width]["masks"][mask]
                diffs[mask] = np.subtract(ext["mp3_values"], ext["mp2_values"])
        for j, values in enumerate((interaction, diffs["010100"], diffs["111111"])):
            ax = axes[j]
            n = len(values)
            labels[j].append(f"d = {width}\nn = {n}")
            ax.scatter(i + np.linspace(-0.18, 0.18, n), values, s=19, color="#80aabf", alpha=0.8)
            err = t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n) if n > 1 else None
            ax.errorbar(i, values.mean(), yerr=err, fmt="D", color="#093c57", capsize=5, zorder=4)
    for ax, ticks in zip(axes, labels):
        ax.set_xticks(range(len(dims)), ticks)
        ax.set_xlim(-0.5, len(dims) - 0.5)
    fig.text(0.5, 0.035, "Dots show paired seeds. Diamonds show means with 95% paired t intervals. Positive changes favor MetaPhase 3.0.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--extension", help="Optional extended paired utility runs")
    parser.add_argument("--out", default="results_v3/fig_v3_h8_interference.png")
    args = parser.parse_args()
    plot_h8(args.input, args.out, args.extension)
