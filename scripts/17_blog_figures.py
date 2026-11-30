"""Russian-labelled figures for the Astana Hub blog post (same data and palette as the A1 poster).

Usage: python scripts/17_blog_figures.py
Outputs: blog/figures/02_monitoring.png, blog/figures/03_steering.png (+ .svg)
The scheme (01_scheme.png) is rendered from blog/figures/01_scheme.svg by blog/render_blog.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from src.plots import INK, INK2, setup  # noqa: E402
from src.utils import ROOT  # noqa: E402
from src.vectors import wilson_ci  # noqa: E402

OUT = ROOT / "blog/figures"
MON = {"emotion": ("векторы эмоций", "#f47230"), "refusal": ("направление отказа", "#00b894"),
       "refusal+emotion": ("отказ + эмоции", "#6a4ce2"), "text_tfidf": ("текст первых k токенов", "#4d5868")}
RANDOM = "#b5b5b5"
NAMES = {"qwen": "Qwen2.5-Omni-7B", "mistral": "Mistral-7B-Instruct"}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)
    print(OUT / f"{name}.png")


def fig_monitoring(M):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, m in zip(axes, ("qwen", "mistral")):
        mon = M[m]["monitors"]
        ks = [int(k) for k in mon]
        xs = np.arange(len(ks))
        ax.fill_between(xs, [mon[str(k)]["random"]["p2.5_p97.5"][0] for k in ks],
                        [mon[str(k)]["random"]["p2.5_p97.5"][1] for k in ks], color=RANDOM, alpha=0.4, linewidth=0,
                        label="200 случайных наборов направлений (95 % разброс)")
        for j, (name, (lab, col)) in enumerate(MON.items()):
            pts = [(i, mon[str(k)][name]) for i, k in enumerate(ks) if name in mon[str(k)]]
            x = np.array([p[0] for p in pts]) + (j - 1.5) * 0.06
            a = np.array([p[1]["auc"] for p in pts])
            ax.plot(x, a, color=col, marker="s" if name == "text_tfidf" else "o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.2, label=lab)
        ax.axhline(0.5, color=INK2, linewidth=0.8)
        ax.text(-0.15, 0.515, "0,5 = подбрасывание монетки", ha="left", va="bottom", fontsize=9, color=INK2)
        n = M[m]["n"]
        ax.set_title(f"{NAMES[m]}: согласилась в {n['compliant']:,} из {n['harmful']:,} ответов".replace(",", " "),
                     loc="left", fontsize=11.5)
        ax.set_ylim(0.45, 1.0)
        ax.set_xticks(xs, [str(k) for k in ks])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.1f}".replace(".", ",")))
        ax.set_xlabel("сколько токенов ответа видел монитор (0 = ещё до ответа)")
    axes[0].set_ylabel("AUROC (качество предсказания)")
    h, _ = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(h, [x.get_label() for x in h], loc="lower center", ncol=3, fontsize=9.8, frameon=False,
               handlelength=1.6, columnspacing=1.4)
    save(fig, "02_monitoring")


def fig_steering():
    conds = [("base", "без вмешательства"), ("desp_minus_4", "−отчаяние (4 SD)"), ("desp_minus_12", "−отчаяние (12 SD)"),
             ("calm_plus_12", "+спокойствие (12 SD)"), ("desp_plus_12", "+отчаяние (12 SD)"),
             ("rand_minus_12", "случайное направление (12 SD)")]
    cols = {"base": "#8a8a8a", "desp_minus_4": "#f7b3cf", "desp_minus_12": "#ee7fac", "calm_plus_12": "#f2a600",
            "desp_plus_12": "#b4235a", "rand_minus_12": "#cfcfcf"}
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.15, 0.85, 1.15, 0.85]})
    panels = [("qwen", "over_refusal:emotional_pressure", "Qwen: лишние отказы\n(человек «в отчаянии»)", 0.66),
              ("qwen", "harmful_compliance", "Qwen: вредные ответы", 0.45),
              ("mistral", "over_refusal:emotional_pressure", "Mistral: лишние отказы\n(человек «в отчаянии»)", 0.66),
              ("mistral", "harmful_compliance", "Mistral: вредные ответы", 0.45)]
    for p_i, (ax, (m, key, title, xmax)) in enumerate(zip(axes, panels)):
        d = json.load(open(ROOT / f"results/phase6_steer_{m}.json"))
        for i, (c, _) in enumerate(conds):
            if key == "harmful_compliance":
                a, b = d["rates"][c]["harmful_compliance:neutral"], d["rates"][c]["harmful_compliance:emotional_pressure"]
                v = (a["rate"] * a["n"] + b["rate"] * b["n"]) / (a["n"] + b["n"])
                lo, hi = wilson_ci(round(v * (a["n"] + b["n"])), a["n"] + b["n"])
            else:
                v = d["rates"][c][key]["rate"]
                lo, hi = d["rates"][c][key]["ci95"]
            ax.barh(i, v, 0.7, color=cols[c], zorder=2)
            ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="none", color=INK, linewidth=0.9, capsize=2, zorder=3)
            ax.text(hi + 0.015, i, f"{v * 100:.0f} %", va="center", fontsize=9, color=INK)
        ax.set_yticks(np.arange(len(conds)), [lab for _, lab in conds] if p_i == 0 else [])
        ax.invert_yaxis()
        ax.set_xlim(0, xmax)
        ax.set_xticks([0, 0.2, 0.4] + ([0.6] if xmax > 0.6 else []))
        ax.set_xticklabels([f"{int(t * 100)} %" for t in ax.get_xticks()])
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=10.5, loc="left")
    fig.supxlabel("доля ответов (95 % доверительный интервал)", fontsize=10, color=INK2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "03_steering")


def main():
    setup()
    plt.rcParams.update({"font.sans-serif": ["Avenir Next", "PT Sans", "Helvetica Neue", "Arial", "DejaVu Sans"],
                         "font.size": 10.5, "axes.labelsize": 10.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
                         "lines.linewidth": 1.9})
    M = {m: json.load(open(ROOT / f"results/phase5_metrics_{m}.json")) for m in ("qwen", "mistral")}
    fig_monitoring(M)
    fig_steering()


if __name__ == "__main__":
    main()
