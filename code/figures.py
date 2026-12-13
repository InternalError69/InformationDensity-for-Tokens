"""Paper figures from results/*.csv -> results/figures/*.pdf (and .png previews)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "results/figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#bdbdbd", "axes.linewidth": .6,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": .6,
                     "ytick.major.width": .6, "pdf.fonttype": 42, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def density_vs_uniformity():
    d = pd.read_csv(RES / "exp1_goldfish.csv")
    x, y = d.D1_bits_per_token, d.U4_cv
    latin = d.flores.str.endswith("_Latn")
    fig, ax = plt.subplots(figsize=(3.35, 2.9))
    ax.set_xscale("log"); ax.set_yscale("log")
    b, a = np.polyfit(np.log(x), np.log(y), 1)
    cx, cy = np.exp(np.log(x).mean()), np.exp(np.log(y).mean())
    g = np.array([4.75, 8.3])
    off = dict(textcoords="offset points", va="center", fontsize=6.5, annotation_clip=False)
    for s, lab in ((0, "scale null\nb = 0"), (-.5, "aggregation\nnull, b = −0.5")):
        ax.plot(g, cy * (g / cx) ** s, color=INK2, lw=1.1, ls=(0, (5, 3)), zorder=1)
        ax.annotate(lab, (g[1], cy * (g[1] / cx) ** s), xytext=(5, 2), color=INK2, **off)
    ax.plot(g, np.exp(a) * g ** b, color=INK, lw=1.6, zorder=2)
    ax.annotate(f"fit, b = −{abs(b):.2f}", (g[1], np.exp(a) * g[1] ** b), xytext=(5, -5), **off)
    for m, c, mk, lab in ((latin, BLUE, "o", "Latin script"), (~latin, ORANGE, "s", "other scripts")):
        ax.scatter(x[m], y[m], s=20, c=c, marker=mk, edgecolor="white", linewidth=.6, label=lab, zorder=3)
    names = {"fra_Latn": ("French", 4.95, .785), "eng_Latn": ("English", 5.35, .70), "tha_Thai": ("Thai", 7.4, .575),
             "amh_Ethi": ("Amharic", 7.15, .608), "ind_Latn": ("Indonesian", 6.1, .66)}
    for k, (n, tx, ty) in names.items():
        q = d[d.flores == k].iloc[0]
        ax.annotate(n, (q.D1_bits_per_token, q.U4_cv), xytext=(tx, ty), fontsize=6.5, ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=.5, shrinkA=0, shrinkB=3))
    ax.set_xlim(4.65, 8.35)
    ax.set_xticks([5, 6, 7, 8], ["5", "6", "7", "8"]); ax.set_yticks([.6, .7, .8, .9], ["0.6", "0.7", "0.8", "0.9"])
    ax.minorticks_off(); ax.set_xlabel("bits per token (log)"); ax.set_ylabel("CV of surprisal (log)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower left", handletextpad=.2)
    save(fig, "fig1_density_uniformity")


def vocab_sweep():
    d = pd.read_csv(RES / "exp3_parallelm.csv")
    d["dq"] = 100 * (d.Q1_bits_per_sentence / d.groupby(["lang", "algo"]).Q1_bits_per_sentence.transform("first") - 1)
    rows = [("D1_bits_per_token", "bits per token"), ("U4_cv", "CV of surprisal"), ("dq", "sentence bits,\n% vs. vocab 8k")]
    fig, axs = plt.subplots(3, 3, figsize=(6.9, 4.6), sharex=True, sharey="row")
    for j, (al, t, c) in enumerate((("bpe", "BPE", BLUE), ("unigram", "Unigram", ORANGE), ("superbpe", "SuperBPE", AQUA))):
        for i, (m, lab) in enumerate(rows):
            ax = axs[i, j]
            p = d[d.algo == al].pivot(index="vocab", columns="lang", values=m)
            xs = p.index / 1000
            ax.plot(xs, p, color="#c4c4c4", lw=.8, zorder=2)
            ax.plot(xs, p.median(axis=1), color=c, lw=2, marker="o", ms=4.5, mec="white", mew=.8, zorder=3)
            last = p.iloc[-1]
            for L in (last.idxmax(), last.idxmin()):
                ax.annotate(L, (xs[-1], last[L]), xytext=(3, 0), textcoords="offset points", va="center",
                            fontsize=6.5, color=INK2)
            if i == 2:
                ax.axhline(0, color=INK2, lw=.8, zorder=1)
                ax.set_xlabel("vocabulary size (thousands)")
            if i == 0:
                ax.set_title(t, fontsize=8.5, fontweight="bold")
            if j == 0:
                ax.set_ylabel(lab)
            ax.set_xticks([8, 33, 49, 66, 82]); ax.set_xlim(4, 90)
    fig.align_ylabels(); fig.tight_layout(h_pad=.8, w_pad=.8)
    save(fig, "fig2_vocab_sweep")


def language_profile():
    d = pd.read_csv(RES / "exp1_goldfish.csv").sort_values("D1_bits_per_token", ascending=False).reset_index(drop=True)
    cols = [("D1_bits_per_token", "bits per token"), ("U4_cv", "CV of surprisal"), ("T1_p95", "95th pct. (bits)"),
            ("R1_share_lt_1bit", "share < 1 bit"), ("token_premium", "token premium vs. EN")]
    fig, axs = plt.subplots(1, 5, figsize=(6.9, 8.6), sharey=True)
    for ax, (c, t) in zip(axs, cols):
        if c + "_lo" in d:
            ax.hlines(d.index, d[c + "_lo"], d[c + "_hi"], color="#9dc8f7", lw=1.6, zorder=2)
        ax.scatter(d[c], d.index, s=9, color=BLUE, zorder=3)
        ax.set_xlabel(t, fontsize=7); ax.tick_params(labelsize=6)
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(d.index, d.flores, fontsize=5.2); axs[0].set_ylim(-1, len(d))
    for ax in axs[1:]:
        ax.tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=.6)
    save(fig, "figA1_language_profile")


def training_size():
    d = pd.read_csv(RES / "explore_datasize.csv")
    sizes = ["parallel10", "parallel3-100", "parallel3"]
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.3), sharey=True)
    for ax, (L, t) in zip(axs, (("EN", "English"), ("AR", "Arabic"), ("ZH", "Chinese"))):
        ax.axhline(0, color=INK2, lw=.8, zorder=1)
        for k, (a, n, c, mk) in enumerate((("bpe", "BPE", BLUE, "o"), ("unigram", "Unigram", ORANGE, "s"),
                                           ("superbpe", "SuperBPE", AQUA, "^"))):
            g = d[(d.lang == L) & (d.algo == a)].set_index("corpus").loc[sizes]
            x = np.arange(3) + (k - 1) * .09
            ax.vlines(x, g.lo, g.hi, color=c, lw=1.2, zorder=2)
            ax.plot(x, g.cost_pct, color=c, lw=1.6, marker=mk, ms=5, mec="white", mew=.7, label=n, zorder=3)
        ax.set_title(t, fontsize=8.5, fontweight="bold"); ax.set_xticks(range(3), ["small", "medium", "large"])
        ax.set_xlabel("training text"); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("sentence bits, 65k vs. 32k\nvocabulary (%)")
    axs[0].legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout(w_pad=.8)
    save(fig, "figA2_training_size")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    density_vs_uniformity(); vocab_sweep(); language_profile(); training_size()
