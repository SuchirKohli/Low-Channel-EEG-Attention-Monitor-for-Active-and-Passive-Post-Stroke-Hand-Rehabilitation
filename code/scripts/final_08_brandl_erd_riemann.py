"""Final 08 - can mild, intermittent distraction be detected with event-locked
or covariance-based features? (Brandl & Blankertz 2020, 16 participants.)

Question: final_04 showed that the ongoing band-power attention score does not
separate clean motor imagery (MI) from MI under news / flicker / vibro-tactile
stimulation (median AUC ~0.52-0.54). Here we test two alternatives:

  A. Per-trial ERD (event-related desynchronisation): log mu (8-12 Hz) and
     beta (13-30 Hz) power in the MI window [0.5, 4.5] s minus the pre-cue
     window [-1.5, 0] s, at C3 / Cz / C4 (common average over the 8-channel
     target montage). Contra/ipsi relative to the imagined hand.
     (i) group effect: is ERD weaker under distraction? (paired, per subject)
     (ii) per-trial classifier (shrinkage LDA on the ERD features).
  B. Riemannian geometry: OAS covariance of the trial window (8-30 Hz),
     tangent space + logistic regression [Barachant 2012]. Channel sets:
     target8 and the full 63-channel cap. Control: the same on the pre-cue
     window [-2, 0] s (no MI) - shows whether detection is specific to the
     movement period or a general state difference.
  Sanity check: Riemannian left- vs right-hand MI on clean trials.

Split (same as final_04): per class, blocks in time order, first half of the
blocks = training/calibration, second half = test; no block is split. Labels
y = 1 clean ("focused"), 0 distracted. Artifact rejection: robust ptp
(median + 5 MAD) on target8 over [-2, 4.5] s.
Group statistics: sign-flip randomisation (AUC vs 0.5; ERD difference vs 0),
Holm across the main distractors per method.

Run: ./run.sh scripts/final_08_brandl_erd_riemann.py [--jobs 4]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import mne
from joblib import Parallel, delayed
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurorehab import config as C                        # noqa: E402
from neurorehab import evaluation as E                    # noqa: E402
from neurorehab.brandl import load_brandl                 # noqa: E402

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA  # noqa: E402
from sklearn.linear_model import LogisticRegression       # noqa: E402
from sklearn.pipeline import make_pipeline                # noqa: E402
from sklearn.preprocessing import StandardScaler          # noqa: E402
from pyriemann.estimation import Covariances              # noqa: E402
from pyriemann.tangentspace import TangentSpace           # noqa: E402

mne.set_log_level("ERROR")
SF = 250.0
TMIN, TMAX = -2.0, 4.5
MAIN = ["news", "flicker", "stimulation"]
CONFOUND = ["eyes", "numbers"]
T8 = C.MONTAGES["target8"]
REJECT_MAD = 5.0
BANDS = {"mu": (8.0, 12.0), "beta": (13.0, 30.0)}


def _idx(t0, t1):
    return slice(int(round((t0 - TMIN) * SF)), int(round((t1 - TMIN) * SF)))


def logpow(X, band):
    f, P = signal.welch(X, fs=SF, nperseg=int(SF), noverlap=int(SF) // 2, axis=-1)
    m = (f >= band[0]) & (f <= band[1])
    return np.log(P[..., m].mean(-1))


def envelope(X, band):
    b, a = signal.butter(4, band, btype="band", fs=SF)
    return np.abs(signal.hilbert(signal.filtfilt(b, a, X, axis=-1), axis=-1)) ** 2


def split(meta, dist):
    m = meta.ok & meta.task.isin(["clean", dist])
    cal = np.zeros(len(meta), bool)
    for t in ("clean", dist):
        blocks = meta[m & (meta.task == t)].sort_values("onset").block.unique()
        cal |= (m & (meta.task == t) & meta.block.isin(set(blocks[: len(blocks) // 2]))).to_numpy()
    return cal, m.to_numpy() & ~cal, (meta.task == "clean").astype(int).to_numpy()


def ts_lr():
    return make_pipeline(TangentSpace(metric="riemann"),
                         LogisticRegression(C=1.0, max_iter=2000))


def subject(pp):
    raw, ev = load_brandl(pp, "feedback")
    ev = ev.reset_index(drop=True)
    ch = raw.ch_names
    lp = raw.copy().notch_filter([50.0, 100.0]).filter(1.0, 40.0).get_data() * 1e6
    on = np.round(ev.onset.to_numpy() * SF).astype(int)
    keep = (on + int(TMIN * SF) >= 0) & (on + int(TMAX * SF) <= lp.shape[1])
    ev, on = ev[keep].reset_index(drop=True), on[keep]
    n = int(round((TMAX - TMIN) * SF))
    X = np.stack([lp[:, o + int(TMIN * SF): o + int(TMIN * SF) + n] for o in on])  # trials x ch x t
    t8 = [ch.index(c) for c in T8]
    pt = np.ptp(X[:, t8], axis=-1).max(1)
    med = np.median(pt)
    ev["ok"] = pt < med + REJECT_MAD * 1.4826 * np.median(np.abs(pt - med))

    # ---------- A. ERD features (CAR over target8) ----------------------------
    X8 = X[:, t8] - X[:, t8].mean(1, keepdims=True)
    ci = {c: T8.index(c) for c in ("C3", "Cz", "C4")}
    base, task = X8[..., _idx(-1.5, 0.0)], X8[..., _idx(0.5, 4.5)]
    erd = {}
    for b, rng in BANDS.items():
        d = logpow(task, rng) - logpow(base, rng)           # trials x 8 (log ratio; <0 = ERD)
        left = (ev.side == "left").to_numpy()
        erd[f"{b}_contra"] = np.where(left, d[:, ci["C4"]], d[:, ci["C3"]])
        erd[f"{b}_ipsi"] = np.where(left, d[:, ci["C3"]], d[:, ci["C4"]])
        erd[f"{b}_cz"] = d[:, ci["Cz"]]
        erd[f"{b}_base_contra"] = np.where(left, logpow(base, rng)[:, ci["C4"]],
                                           logpow(base, rng)[:, ci["C3"]])
    erd_df = pd.DataFrame(erd)
    feat_cols = [c for c in erd_df if "base" not in c]
    Fe = erd_df[feat_cols].to_numpy()

    # time course (contralateral C3/C4, dB re [-1.5, 0] s), 0.125-s bins
    tc = {}
    for b, rng in BANDS.items():
        env = envelope(X8[:, [ci["C3"], ci["C4"]]], rng)
        con = np.where((ev.side == "left").to_numpy()[:, None], env[:, 1], env[:, 0])
        k = int(0.125 * SF)
        con = con[:, : con.shape[1] // k * k].reshape(len(con), -1, k).mean(-1)
        nb = con.shape[1]
        tb = TMIN + (np.arange(nb) + 0.5) * 0.125
        bm = (tb >= -1.5) & (tb < 0)
        db = 10 * np.log10(con / con[:, bm].mean(1, keepdims=True))
        for t in ["clean"] + MAIN + CONFOUND:
            sel = (ev.task == t).to_numpy() & ev.ok.to_numpy()
            tc[(b, t)] = db[sel].mean(0)
    tc_rows = [dict(pp=pp, band=b, task=t, t_s=float(x), db=float(v))
               for (b, t), arr in tc.items() for x, v in zip(tb, arr)]

    # ---------- B. covariances -------------------------------------------------
    bb, ab = signal.butter(4, (8.0, 30.0), btype="band", fs=SF)
    Xf = signal.filtfilt(bb, ab, X, axis=-1)
    covs = {}
    est = Covariances(estimator="oas")
    for cs_name, cs in (("target8", t8), ("full63", list(range(len(ch))))):
        covs[(cs_name, "mi")] = est.fit_transform(Xf[:, cs][..., _idx(0.5, 4.5)])
        covs[(cs_name, "precue")] = est.fit_transform(Xf[:, cs][..., _idx(-2.0, 0.0)])

    rows, erd_rows = [], []
    for dist in MAIN + CONFOUND:
        cal, te, y = split(ev, dist)
        r = dict(pp=pp, distractor=dist, n_cal=int(cal.sum()), n_test=int(te.sum()))
        m = LDA(solver="lsqr", shrinkage="auto").fit(Fe[cal], y[cal])
        r["auc_erd_lda"] = E.auc(y[te], m.decision_function(Fe[te]))
        for (cs_name, win), Cv in covs.items():
            clf = ts_lr().fit(Cv[cal], y[cal])
            r[f"auc_riemann_{cs_name}_{win}"] = E.auc(y[te], clf.decision_function(Cv[te]))
        rows.append(r)
        ok = ev.ok.to_numpy()
        for col in erd_df:
            erd_rows.append(dict(pp=pp, distractor=dist, feature=col,
                                 clean=float(erd_df[col][ok & (ev.task == "clean").to_numpy()].mean()),
                                 dist=float(erd_df[col][ok & (ev.task == dist).to_numpy()].mean())))
    # sanity: left vs right MI on clean trials (block split as above)
    cm = (ev.task == "clean").to_numpy() & ev.ok.to_numpy()
    blocks = ev[cm].sort_values("onset").block.unique()
    cal = cm & ev.block.isin(set(blocks[: len(blocks) // 2])).to_numpy()
    te = cm & ~cal
    yl = (ev.side == "left").astype(int).to_numpy()
    lr = {}
    for cs_name in ("target8", "full63"):
        clf = ts_lr().fit(covs[(cs_name, "mi")][cal], yl[cal])
        lr[f"auc_lr_{cs_name}"] = E.auc(yl[te], clf.decision_function(covs[(cs_name, "mi")][te]))
    return rows, erd_rows, tc_rows, dict(pp=pp, n_trials=len(ev),
                                         n_rejected=int((~ev.ok).sum()), **lr)


def group(res, cols):
    out = []
    for col in cols:
        for dist in MAIN + CONFOUND:
            v = res.loc[res.distractor == dist, col].to_numpy()
            _, p = E.sign_flip_test(v, 0.5)
            out.append(dict(method=col, distractor=dist, median=np.nanmedian(v),
                            q1=np.nanpercentile(v, 25), q3=np.nanpercentile(v, 75),
                            n_ge_070=int((v >= 0.70).sum()), n=int((~np.isnan(v)).sum()), p=p))
    g = pd.DataFrame(out)
    g["p_holm_main"] = np.nan
    for col in cols:
        m = (g.method == col) & g.distractor.isin(MAIN)
        g.loc[m, "p_holm_main"] = E.holm(g.loc[m, "p"].to_numpy())
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    pps = [p for p in range(1, 17) if (C.BRANDL_DIR / f"pp{p}.mat").exists()]
    outs = Parallel(n_jobs=a.jobs, verbose=5)(delayed(subject)(p) for p in pps)
    res = pd.DataFrame([r for o in outs for r in o[0]])
    erd = pd.DataFrame([r for o in outs for r in o[1]])
    tc = pd.DataFrame([r for o in outs for r in o[2]])
    lr = pd.DataFrame([o[3] for o in outs])
    old = pd.read_csv(C.TABLE_DIR / "final_brandl_results.csv")[
        ["pp", "distractor", "auc_subject_only", "auc_emg_proxy"]]
    res = res.merge(old, on=["pp", "distractor"], how="left")
    T = C.TABLE_DIR
    res.to_csv(T / "final_brandl_erd_riemann_auc.csv", index=False)
    erd.to_csv(T / "final_brandl_erd_values.csv", index=False)
    tc.to_csv(T / "final_brandl_erd_timecourse.csv", index=False)
    lr.to_csv(T / "final_brandl_lr_sanity.csv", index=False)

    cols = ["auc_subject_only", "auc_erd_lda", "auc_riemann_target8_mi",
            "auc_riemann_target8_precue", "auc_riemann_full63_mi",
            "auc_riemann_full63_precue", "auc_emg_proxy"]
    g = group(res, cols)
    g.to_csv(T / "final_brandl_erd_riemann_group.csv", index=False)

    # ERD group effect: clean minus distracted (positive = weaker ERD under distraction
    # for log-ratio features, because ERD is negative)
    eg = []
    for (dist, feat), s in erd.groupby(["distractor", "feature"]):
        d = (s.dist - s.clean).to_numpy()
        _, p_up = E.sign_flip_test(d, 0.0)
        _, p_dn = E.sign_flip_test(-d, 0.0)
        eg.append(dict(distractor=dist, feature=feat, clean_mean=s.clean.mean(),
                       dist_mean=s.dist.mean(), diff_mean=d.mean(),
                       n_pos=int((d > 0).sum()), n=len(d), p_two=min(1.0, 2 * min(p_up, p_dn))))
    eg = pd.DataFrame(eg)
    eg["p_holm"] = np.nan
    for feat in eg.feature.unique():
        m = (eg.feature == feat) & eg.distractor.isin(MAIN)
        eg.loc[m, "p_holm"] = E.holm(eg.loc[m, "p_two"].to_numpy())
    eg.to_csv(T / "final_brandl_erd_group.csv", index=False)

    # ---- numbers file --------------------------------------------------------
    L = ["# Brandl: ERD and Riemannian test for mild distraction (final_08)", "",
         f"Participants: {len(lr)}; trials rejected (robust ptp): "
         f"{lr.n_rejected.sum()} of {lr.n_trials.sum()}.", "",
         "Sanity check, left vs right MI on clean trials (Riemannian, held-out blocks): "
         f"target8 median AUC {lr.auc_lr_target8.median():.2f}, "
         f"full63 {lr.auc_lr_full63.median():.2f}.", "",
         "## Clean vs distracted, held-out blocks (median [IQR], n >= 0.70, sign-flip p, Holm over main)", "",
         "| method | distractor | median AUC | IQR | n>=0.70 | p | p Holm |", "|---|---|---|---|---|---|---|"]
    for _, r in g.iterrows():
        L.append(f"| {r.method} | {r.distractor} | {r['median']:.2f} | {r.q1:.2f}-{r.q3:.2f} | "
                 f"{r.n_ge_070}/{r.n} | {r.p:.4f} | "
                 + ("" if np.isnan(r.p_holm_main) else f"{r.p_holm_main:.4f}") + " |")
    L += ["", "## ERD (log power ratio MI/pre-cue; negative = desynchronisation)", "",
          "| feature | distractor | clean | distracted | diff | n diff>0 | p (two-sided) | p Holm |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in eg.sort_values(["feature", "distractor"]).iterrows():
        L.append(f"| {r.feature} | {r.distractor} | {r.clean_mean:.3f} | {r.dist_mean:.3f} | "
                 f"{r.diff_mean:+.3f} | {r.n_pos}/{r.n} | {r.p_two:.4f} | "
                 + ("" if np.isnan(r.p_holm) else f"{r.p_holm:.4f}") + " |")
    (T / "final_numbers_brandl_erd.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
