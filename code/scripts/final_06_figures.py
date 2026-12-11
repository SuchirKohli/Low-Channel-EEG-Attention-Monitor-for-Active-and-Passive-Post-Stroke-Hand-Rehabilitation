"""Final 06 - report figures + the merged numbers file.

Figures (results/figures/, PNG + PDF):
  Fig_final_attention.png  learning curve | per-subject AUC + 95% CI |
                           reliability | controls | example replay
  Fig_final_ladders.png    channel ladders: EEGMAT, Brandl, EEGMMIDB
  Fig_final_brandl.png     external test per distractor
  Fig_final_movement.png   detector replay example | detection latency
Tables: results/tables/final_attn_subject_ci.csv, final_numbers.md (merged).

Run: ./run.sh scripts/final_06_figures.py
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
from neurorehab import evaluation as E                # noqa: E402

T, FIG = C.TABLE_DIR, C.FIG_DIR
# validated reference categorical order (dataviz palette, light mode)
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, INK, INK2 = "#9c9c9c", "#1f1f1f", "#5c5c5c"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "legend.frameon": False, "lines.linewidth": 2})


def chance(ax, y=0.5, label="chance"):
    ax.axhline(y, color=GREY, lw=1, ls="--", zorder=0)
    ax.text(ax.get_xlim()[1], y, f" {label}", va="center", ha="left", color=INK2, fontsize=7)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
def fig_attention():
    res = pd.read_csv(T / "final_attn_within.csv")
    res = res[res.tag.isna() & (res.features == "core")]
    preds = pd.read_csv(T / "final_attn_predictions.csv")
    unc = pd.read_csv(T / "final_attn_uncertainty.csv")
    ctrl = pd.read_csv(T / "final_attn_controls.csv")
    allres = pd.read_csv(T / "final_attn_within.csv")
    for tag, col in (("relpower", "auc_relpower_calibrated"), ("noalpha", "auc_noalpha_calibrated")):
        if col not in ctrl:
            s = allres[(allres.tag == tag) & (allres["mode"] == "calibrated")].set_index("subject").auc
            ctrl[col] = ctrl.subject.map(s)
    # per-subject block-bootstrap CI (calibrated 48%)
    ci = []
    for k, g in preds[preds["mode"] == "calibrated"].groupby("subject"):
        lo, hi = E.block_bootstrap_auc_ci(g.y, g.score, n_boot=500)
        ci.append(dict(subject=k, auc=E.auc(g.y, g.score), ci_lo=lo, ci_hi=hi))
    ci = pd.DataFrame(ci).sort_values("auc")
    ci.to_csv(T / "final_attn_subject_ci.csv", index=False)

    fig, ax = plt.subplots(2, 3, figsize=(11, 6.2))
    ax = ax.ravel()
    # (a) learning curve
    a = ax[0]
    for mode, col in (("calibrated", S1), ("subject_only", S2)):
        g = res[res["mode"].isin([mode, "zero_shot"]) if mode == "calibrated" else res["mode"] == mode]
        q = g.groupby("frac").auc.quantile([.25, .5, .75]).unstack()
        a.fill_between(q.index * 100, q[.25], q[.75], color=col, alpha=.15, lw=0)
        a.plot(q.index * 100, q[.5], "-o", color=col, ms=4,
               label="pre-trained + calibrated" if mode == "calibrated" else "subject-only")
    a.set(xlabel="calibration data (% of each recording)", ylabel="held-out AUC (median, IQR)",
          title="(a) How much calibration is needed", ylim=(0.3, 1.0))
    a.axhline(C.FINAL["auc_target"], color=S4, lw=1, ls=":")
    a.text(49, C.FINAL["auc_target"] - .035, "target 0.70", color=INK2, fontsize=7, ha="right")
    chance(a)
    a.legend(loc="lower right", fontsize=7)
    # (b) per-subject AUC with CI
    a = ax[1]
    x = np.arange(len(ci))
    a.vlines(x, ci.ci_lo, ci.ci_hi, color=S1, alpha=.4, lw=1.5)
    a.plot(x, ci.auc, "o", color=S1, ms=4)
    a.set(xticks=[], xlabel=f"subjects, sorted (N = {len(ci)})", ylabel="AUC (95% block-bootstrap CI)",
          title="(b) Per-subject AUC, calibrated (48%)", ylim=(0, 1.02))
    a.axhline(C.FINAL["auc_target"], color=S4, lw=1, ls=":")
    chance(a)
    # (c) reliability
    a = ax[2]
    for mode, col in (("calibrated", S1), ("zero_shot", S2)):
        r = unc[(unc["mode"] == mode) & (unc.bin != "summary")].astype({"mean_conf": float, "frac_focused": float})
        sm = unc[(unc["mode"] == mode) & (unc.bin == "summary")].iloc[0]
        a.plot(r.mean_conf * 100, r.frac_focused * 100, "-o", color=col, ms=4,
               label=f"{mode.replace('_', '-')} (ECE {float(sm.ece):.2f})")
    a.plot([0, 100], [0, 100], color=GREY, lw=1, ls="--")
    a.set(xlabel="score (predicted % focused)", ylabel="observed % focused windows",
          title="(c) Is the score's probability honest?", xlim=(0, 100), ylim=(0, 100))
    a.legend(loc="upper left", fontsize=7)
    # (d) controls
    a = ax[3]
    items = [("score: calibrated", "auc_calibrated", S1), ("score: subject-only", "auc_subject_only", S1),
             ("relative power", "auc_relpower_calibrated", S1), ("no alpha features", "auc_noalpha_calibrated", S1),
             ("drift: rest vs rest", "auc_drift_rest_vs_rest", GREY),
             ("30–45 Hz power only", "auc_hf_proxy", S2), ("Pope β/(α+θ)", "auc_pope", GREY)]
    meds = [ctrl[c].median() for _, c, _ in items]
    a.barh(range(len(items))[::-1], meds, color=[c for *_, c in items], height=.6)
    for i, m in zip(range(len(items))[::-1], meds):
        a.text(m + .01, i, f"{m:.2f}", va="center", fontsize=7, color=INK)
    a.set(yticks=range(len(items))[::-1], yticklabels=[n for n, *_ in items], xlim=(0, 1.1),
          xlabel="median held-out AUC", title="(d) Controls")
    a.axvline(.5, color=GREY, lw=1, ls="--")
    # (e) example replay
    a = ax[4]
    demo = [f for f in sorted((C.RESULTS_DIR / "demo").glob("attention_eegmat_S*.csv"))
            if "upper" not in f.name]
    if demo:
        d = pd.read_csv(demo[0])
        a.fill_between(d.t_s, d.attention_lo, d.attention_hi, color=S1, alpha=.2, lw=0,
                       label="uncertainty band")
        a.plot(d.t_s, d.attention_0_100, color=S1, lw=1.5, label="attention score")
        a.axvspan(62, d.t_s.max(), color=S2, alpha=.07)
        a.text(31, 103, "rest", ha="center", color=INK2, fontsize=7)
        a.text(93, 103, "mental arithmetic", ha="center", color=INK2, fontsize=7)
        a.axhline(50, color=GREY, lw=1, ls="--")
        a.set(xlabel="time (s)", ylabel="score (0–100)", ylim=(0, 108),
              title=f"(e) Online replay, typical subject ({demo[0].stem.split('_')[-1]})")
        a.legend(loc="lower left", fontsize=7)
    # (f) G vs B
    a = ax[5]
    for i, (lab, g) in enumerate((("good counters", 1), ("poor counters", 0))):
        v = ctrl[ctrl["Count quality"] == g].auc_calibrated
        a.boxplot(v, positions=[i], widths=.5, patch_artist=True,
                  boxprops=dict(facecolor=[S1, S2][i], alpha=.35, edgecolor=INK2),
                  medianprops=dict(color=INK), whiskerprops=dict(color=INK2),
                  capprops=dict(color=INK2), showfliers=False)
        a.plot(np.full(len(v), i) + np.random.default_rng(0).uniform(-.12, .12, len(v)), v,
               "o", ms=3, color=[S1, S2][i])
    a.set(xticks=[0, 1], xticklabels=[f"good (n={int((ctrl['Count quality'] == 1).sum())})",
                                      f"poor (n={int((ctrl['Count quality'] == 0).sum())})"],
          ylabel="AUC, calibrated", title="(f) Good vs. poor counters", ylim=(0, 1.02))
    chance(a)
    fig.suptitle("Attention score on EEGMAT (rest = focused, serial subtraction = distracted)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, "Fig_final_attention")


def _ladder(ax, lad, title, eight):
    for bs, col in (("theta_alpha_beta", S1), ("theta_alpha_only", S3)):
        L = lad[lad.bands == bs] if "bands" in lad else lad
        if L.empty:
            continue
        named = L[L.kind == "named"].groupby("n_ch").auc.median().sort_index()
        rnd = L[L.kind == "random"].groupby(["subject", "n_ch"]).auc.median().reset_index()
        q = rnd.groupby("n_ch").auc.quantile([.25, .5, .75]).unstack()
        ax.fill_between(q.index, q[.25], q[.75], color=col, alpha=.12, lw=0)
        ax.plot(q.index, q[.5], ":", color=col, lw=1.5)
        lab = {"theta_alpha_beta": "θ/α/β", "theta_alpha_only": "θ/α only"}.get(bs, "θ/μ/β")
        ax.plot(named.index, named.values, "-o", color=col, ms=4, label=f"region-based ({lab})")
        if "bands" not in lad:
            break
    ax.plot([], [], ":", color=INK2, label="random sets (median, IQR)")
    ax.axvline(eight, color=S4, lw=1, ls=":")
    ax.set(xscale="log", xlabel="channels", ylabel="median AUC", title=title, ylim=(0.4, 1.02))
    ns = sorted(set(lad[lad.kind == "named"].n_ch))
    ax.set_xticks(ns)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(n) for n in ns]))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.tick_params(axis="x", labelsize=6.5)
    chance(ax)
    ax.legend(loc="lower right", fontsize=6.5)


def fig_ladders():
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    _ladder(ax[0], pd.read_csv(T / "final_attn_ladder.csv"), "(a) Attention, EEGMAT (9-ch set)", 9)
    if (T / "final_brandl_ladder.csv").exists():
        _ladder(ax[1], pd.read_csv(T / "final_brandl_ladder.csv"), "(b) Attention, Brandl (exact 8)", 8)
    mv = pd.read_csv(T / "final_move_ladder.csv")
    _ladder(ax[2], mv, "(c) Movement, EEGMMIDB (exact 8)", 8)
    fig.tight_layout()
    save(fig, "Fig_final_ladders")


def fig_brandl():
    f = T / "final_brandl_results.csv"
    if not f.exists():
        return
    r = pd.read_csv(f)
    order = ["news", "flicker", "stimulation", "eyes", "numbers"]
    models = [("auc_zero_shot", "zero-shot (EEGMAT)", S2), ("auc_calibrated", "calibrated", S1),
              ("auc_subject_only", "subject-only", S3), ("auc_emg_proxy", "EMG proxy", GREY)]
    fig, a = plt.subplots(figsize=(8.5, 3.4))
    w = .19
    for j, (c, lab, col) in enumerate(models):
        for i, d in enumerate(order):
            v = r[r.distractor == d][c]
            a.boxplot(v, positions=[i + (j - 1.5) * w], widths=w * .85, patch_artist=True,
                      boxprops=dict(facecolor=col, alpha=.4, edgecolor=INK2), medianprops=dict(color=INK),
                      whiskerprops=dict(color=INK2), capprops=dict(color=INK2), showfliers=False)
        a.plot([], [], "s", color=col, alpha=.6, label=lab)
    a.set(xticks=range(len(order)), xticklabels=["news", "flicker", "vibration", "eyes closed\n(confound)",
                                                 "number search\n(confound)"],
          ylabel="held-out AUC (clean vs distracted)", ylim=(0, 1.02),
          title="External test: motor imagery under distraction (Brandl & Blankertz, N = 16)")
    a.axvline(2.5, color=GREY, lw=.8)
    chance(a)
    a.legend(ncol=4, loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, "Fig_final_brandl")


def fig_movement():
    lat = pd.read_csv(T / "final_move_latency.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw=dict(width_ratios=[2.2, 1]))
    demo = sorted((C.RESULTS_DIR / "demo").glob("movement_eegmmidb_S*.csv"))
    if demo:
        d = pd.read_csv(demo[0])
        a = ax[0]
        mv = d.condition_label != "rest"
        a.fill_between(d.t_s, 0, 1, where=mv, color=S2, alpha=.12, lw=0, step="pre",
                       label="cued movement")
        a.plot(d.t_s, d.p_move, color=S1, lw=1.3, label="P(moving), 1-s smoothed")
        a.axhline(.5, color=GREY, lw=1, ls="--")
        a.set(xlabel="time (s)", ylabel="P(moving)", ylim=(0, 1.05), xlim=(0, 60),
              title=f"(a) Movement detector replay, {demo[0].stem.split('_')[-1]} run 3 (first 60 s)")
        a.legend(loc="upper right", fontsize=7, ncol=2)
    # (b) cue-locked average P(moving) across all subjects / runs / movements
    import joblib
    grid = np.arange(-2.0, 8.01, 0.25)
    curves = []
    for f in sorted((C.RESULTS_DIR / "cache" / "final_eegmmidb_v3").glob("S*.joblib")):
        for tl in joblib.load(f)["timelines"].values():
            ev = pd.DataFrame(tl["ev"])
            for o in ev[ev.desc.isin(["T1", "T2"])].onset:
                curves.append(np.interp(o + grid, tl["t"], tl["p_move_smooth"],
                                        left=np.nan, right=np.nan))
    Cv = np.array(curves)
    m, q1, q3 = np.nanmean(Cv, 0), np.nanpercentile(Cv, 25, 0), np.nanpercentile(Cv, 75, 0)
    a = ax[1]
    a.axvspan(0, 4.1, color=S2, alpha=.12, lw=0, label="cued movement (~4.1 s)")
    a.fill_between(grid, q1, q3, color=S1, alpha=.18, lw=0, label="IQR")
    a.plot(grid, m, color=S1, lw=2, label="mean P(moving)")
    a.axhline(.5, color=GREY, lw=1, ls="--")
    a.set(xlabel="time from cue (s)", ylabel="P(moving)", ylim=(0, 1),
          title=f"(b) Cue-locked, all movements (n = {len(Cv)})")
    a.legend(loc="lower right", fontsize=6.5)
    fig.tight_layout()
    save(fig, "Fig_final_movement")


def fig_summary():
    """One-row figure for the short report: (a) attention on EEGMAT per
    person, (b) the same score on mild distraction (Brandl), (c) 8 channels
    vs full cap for movement."""
    res = pd.read_csv(T / "final_attn_within.csv")
    res = res[res.tag.isna() & (res.features == "core")]
    br = pd.read_csv(T / "final_brandl_results.csv")
    lad = pd.read_csv(T / "final_move_ladder.csv")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1), gridspec_kw=dict(width_ratios=[1.1, 1.2, 1]))
    rng = np.random.default_rng(0)
    a = ax[0]
    for i, (mode, frac, lab, col) in enumerate((("zero_shot", 0.0, "zero-shot", S2),
                                                ("calibrated", 0.48, "calibrated", S1),
                                                ("subject_only", 0.48, "person-only", S3))):
        v = res[(res["mode"] == mode) & (res.frac == frac)].auc
        a.plot(i + rng.uniform(-.18, .18, len(v)), v, "o", ms=3.5, color=col, alpha=.75)
        a.plot([i - .28, i + .28], [v.median()] * 2, color=INK, lw=2)
        a.text(i, 1.04, f"{v.median():.2f}", ha="center", fontsize=8, color=INK)
    a.axhline(C.FINAL["auc_target"], color=S4, lw=1, ls=":")
    a.set(xticks=[0, 1, 2], xticklabels=["zero-shot", "calibrated", "person-only"],
          ylabel="held-out AUC", ylim=(0, 1.1),
          title="(a) Sustained arithmetic (EEGMAT, N = 36)")
    chance(a)
    a = ax[1]
    d = pd.read_csv(C.RESULTS_DIR / "demo" / "attention_eegmat_S09.csv")
    a.axvspan(62, d.t_s.max(), color=S2, alpha=.08, lw=0)
    a.fill_between(d.t_s, d.attention_lo, d.attention_hi, color=S1, alpha=.2, lw=0,
                   label="uncertainty band")
    a.plot(d.t_s, d.attention_0_100, color=S1, lw=1.6, label="attention score (live)")
    for x0, x1, lab in ((0, 62, "focused (rest)"), (62, d.t_s.max(), "mental arithmetic")):
        m = (d.t_s >= x0) & (d.t_s < x1)
        a.plot([x0 + 3, x1 - 3], [d.attention_0_100[m].mean()] * 2, color=INK, lw=1.2, ls="--")
        a.text((x0 + x1) / 2, 96, lab, ha="center", fontsize=7.5, color=INK2)
    a.axhline(50, color=GREY, lw=.8, ls=":")
    a.set(xlabel="time (s)", ylabel="score (0–100)", ylim=(0, 105),
          title="(b) Real-time replay, typical participant")
    a.legend(loc="lower left", fontsize=7)
    a = ax[2]
    named = lad[lad.kind == "named"].groupby("n_ch").auc.median().sort_index()
    rnd = lad[lad.kind == "random"].groupby(["subject", "n_ch"]).auc.median().reset_index()
    q = rnd.groupby("n_ch").auc.quantile([.25, .5, .75]).unstack()
    a.fill_between(q.index, q[.25], q[.75], color=GREY, alpha=.2, lw=0)
    a.plot(q.index, q[.5], ":", color=INK2, lw=1.5, label="random channels")
    a.plot(named.index, named.values, "-o", color=S1, ms=4, label="our region-based sets")
    a.axvline(8, color=S4, lw=1, ls=":")
    a.set(xscale="log", xlabel="channels", ylabel="median AUC", ylim=(0.5, 0.9),
          title="(c) Movement: 8 channels ≈ 64 (N = 105)")
    ns = list(named.index)
    a.set_xticks(ns)
    a.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(n) for n in ns]))
    a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    save(fig, "Fig_final_summary")


def merge_numbers():
    parts = ["final_numbers_attention.md", "final_numbers_movement.md",
             "final_numbers_brandl.md", "final_numbers_demo.md",
             "final_numbers_sample_size.md"]
    txt = ["# Final numbers (auto-generated by final_02 … final_06)", ""]
    for p in parts:
        if (T / p).exists():
            txt += [(T / p).read_text(), ""]
    (T / "final_numbers.md").write_text("\n".join(txt))


if __name__ == "__main__":
    fig_attention()
    fig_ladders()
    fig_brandl()
    fig_movement()
    fig_summary()
    merge_numbers()
    print("figures written to", FIG)
