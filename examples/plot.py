# Plot the recall–QPS curve that search wrote to sift/sift.csv, in the style of the fastGANN paper's figures.
import csv
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogLocator, MaxNLocator, MultipleLocator, NullFormatter

csv_path = "sift/sift.csv"
plot_path = "sift/sift.png"

with open(csv_path, newline="", encoding="utf-8") as csv_file:
    rows = list(csv.DictReader(csv_file))
if not rows:
    raise SystemExit(f"No search results in {csv_path}")
recall = [float(row["recall"]) for row in rows]
qps = [float(row["qps"]) for row in rows]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 9})
fig, ax = plt.subplots(figsize=(3.2, 3.2))
ax.plot(recall, qps, color="#1f9a52", marker="s", ms=4.5, lw=2.0, mfc="white", mew=1.1, label="fastGANN")
low = min(math.floor(min(recall)), 99)  # the recall axis starts at the whole percent below the lowest recall
ax.set_xlim(low, 100)
ax.xaxis.set_major_locator(MultipleLocator(1) if 100 - low <= 8 else MaxNLocator(nbins=6, integer=True))
ax.set_yscale("log")
ax.set_ylim(10 ** math.floor(math.log10(min(qps) / 1.25)), max(qps) * 1.25)  # from the decade below the curve
ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
ax.yaxis.set_major_formatter(LogFormatterMathtext())
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_box_aspect(1)
ax.set_title("sift", pad=3, family="monospace")
ax.set_xlabel(f"Recall@{rows[0]['k']} (%)")
ax.set_ylabel("QPS")
ax.tick_params(length=2.5, pad=2)
ax.grid(True, which="major", lw=0.3, alpha=0.5)
ax.legend(frameon=False, loc="lower left")
fig.tight_layout(pad=0.3)
fig.savefig(plot_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
print(f"Wrote {plot_path}")
