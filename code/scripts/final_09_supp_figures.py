"""Final 09 - extra figure for the supplementary material.

Fig_final_mild_power.png/.pdf
  (a) Brandl mild distractors: median held-out AUC (IQR) of the band-power
      score, ERD-LDA and Riemannian classifiers, during motor imagery (MI) and
      before the cue (pre-cue). Source: final_brandl_erd_riemann_group.csv
      (final_08).
  (b) Sample size for the prospective study: power of the group sign-flip
      test and probability that >= 75% of participants reach AUC 0.70, vs N.
      Source: final_sample_size.csv (final_07).

Run: ./run.sh scripts/final_09_supp_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurorehab import config as C                    # noqa: E402

T, FIG = C.TABLE_DIR, C.FIG_DIR
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, INK, INK2 = "#9c9c9c", "#1f1f1f", "#5c5c5c"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "legend.frameon": False, "lines.linewidth": 2})

METHODS = [  # (column in table, label, colour, hatch)
    ("auc_subject_only", "band-power score", GREY, None),
    ("auc_erd_lda", "ERD + LDA", "#5c5c5c", None),
    ("auc_riemann_target8_mi", "Riemann 8 ch, MI", S1, None),
    ("auc_riemann_target8_precue", "Riemann 8 ch, pre-cue", S1, "///"),
    ("auc_riemann_full63_mi", "Riemann 63 ch, MI", S2, None),
    ("auc_riemann_full63_precue", "Riemann 63 ch, pre-cue", S2, "///"),
]
DISTR = [("news", "news\n(auditory)"), ("flicker", "flicker\n(20 Hz video)"),
         ("stimulation", "vibro-tactile\nstimulation")]


def main():
    g = pd.read_csv(T / "final_brandl_erd_riemann_group.csv")
    ss = pd.read_csv(T / "final_sample_size.csv")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.7),
                               gridspec_kw=dict(width_ratios=[1.75, 1]))
    w = 0.13
    for k, (col, lab, c, h) in enumerate(METHODS):
        x = np.arange(len(DISTR)) + (k - (len(METHODS) - 1) / 2) * w
        r = g[g.method == col].set_index("distractor").loc[[d for d, _ in DISTR]]
        a.bar(x, r["median"] - .5, w * .92, bottom=.5, color=c if h is None else "white",
              edgecolor=c, hatch=h, lw=1, label=lab, zorder=2)
        a.vlines(x, r.q1, r.q3, color=INK, lw=.8, zorder=3)
    a.axhline(.5, color=GREY, lw=1, ls="--", zorder=1)
    a.axhline(.7, color=S4, lw=1, ls=":", zorder=1)
    a.text(-.47, .705, "target 0.70", color=INK2, fontsize=7, ha="left", va="bottom")
    a.set_xticks(range(len(DISTR)), [l for _, l in DISTR])
    a.set_ylim(.4, 1.03)
    a.set_ylabel("held-out AUC (median, IQR)")
    a.set_title("(a) Mild distraction during motor imagery (Brandl, N = 16)", fontsize=9)
    a.legend(ncol=3, fontsize=7, loc="upper left")

    for m, c, lab in (("subject_only", S3, "person-specific"), ("calibrated", S1, "calibrated")):
        d = ss[ss.model == m]
        b.plot(d.n, d.power_group_test, "-o", color=c, ms=4, label=f"{lab}: group test power")
        b.plot(d.n, d.p_meet_criterion, "--o", color=c, ms=3, lw=1.3,
               label=f"{lab}: P(≥ 75% reach 0.70)")
    b.axvline(8, color=S4, lw=1, ls=":")
    b.axhline(.8, color=GREY, lw=1, ls="--")
    b.set_xticks(sorted(ss.n.unique()))
    b.set_ylim(0, 1.02)
    b.set_xlabel("participants (N)")
    b.set_ylabel("probability")
    b.set_title("(b) Sample size (resampled EEGMAT AUCs)", fontsize=9)
    b.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"Fig_final_mild_power.{ext}", dpi=200, bbox_inches="tight")
    print("saved", FIG / "Fig_final_mild_power.png")


if __name__ == "__main__":
    main()
