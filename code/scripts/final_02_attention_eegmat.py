"""Final 02 - attention score on EEGMAT (rest = 'focused', serial subtraction
= 'distracted'). Implements README Section 5.1-5.7 for EEGMAT.

Per subject (36):
  segments  rest_late = last 62 s of the rest file (class 1, "focused")
            task      = 62 s arithmetic          (class 0, "distracted")
            base      = rest before rest_late    (label-free z-score baseline)
            rest_early= the 62 s before rest_late (drift control only)
  windows   2 s; train/calibration windows overlap (0.5 s step), test windows
            don't (2 s step). Every window ends >= 4 s into its segment so the
            4 s PDC window always fits (same window set for every feature set).
  split     test = last 50% of each segment (fixed); 2 s gap; calibration =
            windows ending before calib_end = min(frac * 62 s, 29 s).

Outputs: results/tables/final_attn_*.csv, results/tables/final_numbers_attention.md,
         results/models/final_attention_eegmat.joblib (all-subject model, core
         features, used by final_04 / final_05).

Run: ./run.sh scripts/final_02_attention_eegmat.py [--jobs 4] [--quick]
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import mne
import joblib
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurorehab import config as C                       # noqa: E402
from neurorehab import engagement as EN                  # noqa: E402
from neurorehab import evaluation as E                   # noqa: E402
from neurorehab import features as F                     # noqa: E402

mne.set_log_level("ERROR")
P = C.FINAL
SF = 250.0
SEG_S = 62.0
CACHE = C.RESULTS_DIR / "cache" / "final_eegmat_v2"
CACHE.mkdir(parents=True, exist_ok=True)
MODEL_DIR = C.RESULTS_DIR / "models"
EXTRAS = ("fz_alpha", "wpli", "imcoh", "pdc")
CANDIDATES = {"fz_alpha": "logalpha_Fz", "wpli": "wpli_", "imcoh": "imcoh_",
              "pdc": "pdc_"}
NOALPHA = ["logtheta_Fz", "logbeta_C3", "logbeta_Cz", "logbeta_C4"]
REJECT_V = 150e-6
RNG = np.random.default_rng(C.RANDOM_STATE)


# ----------------------------------------------------------------------------
# Data and features
# ----------------------------------------------------------------------------
def _read(k, part):
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_edf(C.EEGMAT_DIR / f"Subject{k:02d}_{part}.edf",
                              preload=True)
    raw.rename_channels(lambda c: c.replace("EEG ", "").replace("ECG ", ""))
    raw.pick([c for c in raw.ch_names if c not in ("A2-A1", "ECG")])
    raw.rename_channels({c: n for c, n in {"T3": "T7", "T4": "T8", "T5": "P7",
                                           "T6": "P8"}.items() if c in raw.ch_names})
    lp = raw.copy().notch_filter(50.0).filter(1.0, 40.0).resample(SF)
    hf = raw.copy().notch_filter(50.0).filter(1.0, None).resample(SF)
    return lp.get_data(), hf.get_data(), lp.ch_names


def _cut(x, ends, win):
    w = int(round(win * SF))
    return np.stack([x[:, e - w:e] for e in ends])


def _ends(seg_len, start_s, stop_s, step_s):
    """Window end samples between start_s and stop_s (inclusive) in a segment."""
    e = np.arange(start_s, stop_s + 1e-9, step_s)
    e = e[e * SF <= seg_len]
    return np.round(e * SF).astype(int)


def segment_features(x, xh, ch, ends, order):
    X2 = _cut(x, ends, P["win_s"])
    X4 = _cut(x, ends, P["pdc_win_s"])
    Xh = _cut(xh, ends, P["win_s"])
    feat, names = EN.score_features(X2, SF, ch, extras=EXTRAS, X_long=X4,
                                    var_order=order)
    gen, gnames = EN.generic_bandpower(X2, SF, ch, ch)
    hf = F.emg_proxy_logpower(Xh, SF, (30.0, 45.0))
    pope = F.classical_engagement_index(
        X2, SF, [ch.index(c) for c in ("Cz", "Pz", "P3", "P4")])
    occ = np.c_[EN._welch_band(X2[:, ch.index("O1")], SF, C.BANDS["alpha"]),
                EN._welch_band(X2[:, ch.index("O2")], SF, C.BANDS["alpha"])].mean(1)
    # relative power: log band power minus log total (1-40 Hz) power of the
    # same channel -> cancels recording-wide gain / broadband offsets (C-gain)
    tot = {c: EN._welch_band(X2[:, ch.index(c)], SF, (1.0, 40.0))
           for c in ("Fz", "Pz", "C3", "Cz", "C4")}
    core = feat[:, :len(EN.CORE_NAMES)]
    rel = np.column_stack(
        [core[:, 0] - tot["Fz"], core[:, 1] - tot["Pz"],
         core[:, 2] - (tot["Fz"] - tot["Pz"])]
        + [core[:, 3 + j] - tot[c] for j, c in enumerate(("C3", "Cz", "C4"))]
        + [core[:, 6 + j] - tot[c] for j, c in enumerate(("C3", "Cz", "C4"))])
    totall = np.column_stack([EN._welch_band(X2[:, i], SF, (1.0, 40.0))
                              for i in range(len(ch))]).mean(1)
    _, stable = F.pdc_window(X4, SF, [ch.index(c) for c in EN.PDC_CHANS],
                             [(0, 1)], [C.BANDS["theta"]], order)
    ok = (np.ptp(X2, axis=-1).max(axis=1) < REJECT_V)
    return dict(feat=feat, gen=gen, hf=hf, pope=pope, occ=occ, ok=ok,
                rel=rel, totall=totall,
                pdc_stable=stable, t=ends / SF), names, gnames


def subject_data(k):
    f = CACHE / f"S{k:02d}.joblib"
    if f.exists():
        return joblib.load(f)
    rest, rest_h, ch = _read(k, 1)
    task, task_h, _ = _read(k, 2)
    L = int(SEG_S * SF)
    Tr = rest.shape[1]
    segs = dict(rest_late=(rest[:, Tr - L:], rest_h[:, Tr - L:]),
                task=(task[:, :L], task_h[:, :L]),
                base=(rest[:, :Tr - L], rest_h[:, :Tr - L]))
    has_drift = (Tr - 2 * L) >= 10 * SF
    if has_drift:
        segs["rest_early"] = (rest[:, Tr - 2 * L:Tr - L], rest_h[:, Tr - 2 * L:Tr - L])
        segs["base_drift"] = (rest[:, :Tr - 2 * L], rest_h[:, :Tr - 2 * L])
    # MVAR order from baseline windows (4 s)
    xb = segs["base"][0]
    eb = _ends(xb.shape[1], P["pdc_win_s"], xb.shape[1] / SF, 2.0)
    order = F.var_order_bic(_cut(xb, eb, P["pdc_win_s"])[:, [ch.index(c) for c in EN.PDC_CHANS]])
    out = dict(subject=k, ch=ch, order=order, has_drift=has_drift)
    for name, (x, xh) in segs.items():
        n = x.shape[1]
        start = min(4.0, max(2.0, n / SF - 1))
        e_tr = _ends(n, start, n / SF, P["train_step_s"])
        d_tr, names, gnames = segment_features(x, xh, ch, e_tr, order)
        out[name] = dict(train=d_tr)
        if name in ("rest_late", "task", "rest_early"):
            half = SEG_S * (1 - P["test_frac"])
            e_te = _ends(n, half + P["win_s"], SEG_S, P["test_step_s"])
            out[name]["test"] = segment_features(x, xh, ch, e_te, order)[0]
    out["names"], out["gnames"] = names, gnames
    joblib.dump(out, f)
    return out


# ----------------------------------------------------------------------------
# Assembling train / calibration / test sets
# ----------------------------------------------------------------------------
def cols(names, which):
    if which == "core":
        return [names.index(n) for n in EN.CORE_NAMES]
    if which == "noalpha":
        return [names.index(n) for n in NOALPHA]
    base = [names.index(n) for n in EN.CORE_NAMES]
    return base + [i for i, n in enumerate(names) if n.startswith(CANDIDATES[which])]


def normalised(d, key, idx, seg_a="rest_late", seg_b="task", base="base"):
    """Return (Z_train, y_train, t_train, Z_test, y_test) for one subject,
    z-scored to the label-free baseline segment."""
    def get(seg, part, k):
        s = d[seg][part]
        v = s[key] if s[key].ndim == 2 else s[key][:, None]
        v = v[:, idx] if idx is not None else v
        return v[s["ok"]], s["t"][s["ok"]]
    bl = EN.Baseline().fit(get(base, "train", 0)[0])
    out = []
    for part in ("train", "test"):
        Za, ta = get(seg_a, part, 0)
        Zb, tb = get(seg_b, part, 0)
        Z = bl(np.r_[Za, Zb])
        y = np.r_[np.ones(len(Za)), np.zeros(len(Zb))].astype(int)
        out += [Z, y, np.r_[ta, tb]]
    return out


def calib_mask(t, frac):
    end = min(frac * SEG_S, SEG_S * (1 - P["test_frac"]) - P["gap_s"])
    return t <= end + 1e-9


def evaluate(model, Zte, yte):
    pr = model.predict(Zte)
    s = pr["score"]
    return dict(auc=E.auc(yte, s),
                bacc=balanced_accuracy_score(yte, (s >= 50).astype(int)),
                mean_focused=s[yte == 1].mean(), mean_distracted=s[yte == 0].mean(),
                frac_uncertain=pr["uncertain"].mean()), pr


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="6 subjects, n_boot=5")
    a = ap.parse_args()
    subs = list(range(36)) if not a.quick else list(range(6))
    nb = P["n_boot"] if not a.quick else 5
    nb_ablate = 20 if not a.quick else 5

    data = Parallel(n_jobs=a.jobs, verbose=5)(delayed(subject_data)(k) for k in subs)
    names, gnames, ch = data[0]["names"], data[0]["gnames"], data[0]["ch"]
    info = pd.read_csv(C.EEGMAT_DIR / "subject-info.csv")
    info["subject"] = info.Subject.str.replace("Subject", "").astype(int)
    info = info.set_index("subject").loc[subs]

    rej = pd.DataFrame([dict(subject=d["subject"], order=d["order"],
                             **{f"rejected_{s}": int((~d[s]["train"]["ok"]).sum())
                                for s in ("rest_late", "task", "base")})
                        for d in data])
    rej.to_csv(C.TABLE_DIR / "final_attn_preproc_log.csv", index=False)

    # pre-normalised per-subject sets for each feature set
    sets = {}
    for fs in ("core", "noalpha") + EXTRAS:
        idx = cols(names, fs)
        sets[fs] = [normalised(d, "feat", idx) for d in data]

    rows, pred_rows = [], []

    def run_modes(fs, n_boot, fracs, tag="", pre_filter=None):
        out = []
        S = sets[fs]
        for i, k in enumerate(subs):
            Ztr, ytr, ttr, Zte, yte, _ = S[i]
            others = [j for j in range(len(subs)) if j != i and
                      (pre_filter is None or pre_filter(subs[j]))]
            Zp = np.concatenate([S[j][0] for j in others])
            yp = np.concatenate([S[j][1] for j in others])
            gp = np.concatenate([np.full(len(S[j][1]), subs[j]) for j in others])
            pre = EN.AttentionScore(n_boot=n_boot, seed=C.RANDOM_STATE + k).pretrain(Zp, yp, gp)
            for frac in fracs:
                if frac == 0:
                    m, mode = pre, "zero_shot"
                else:
                    cm = calib_mask(ttr, frac)
                    m = copy.deepcopy(pre).calibrate(Ztr[cm], ytr[cm])
                    mode = "calibrated"
                r, pr = evaluate(m, Zte, yte)
                out.append(dict(subject=k, features=fs, mode=mode, frac=frac,
                                tag=tag, **r))
                if frac > 0 and tag == "":
                    so = EN.AttentionScore(n_boot=n_boot, seed=C.RANDOM_STATE + k)
                    so.fit_subject(Ztr[cm], ytr[cm])
                    r2, pr2 = evaluate(so, Zte, yte)
                    out.append(dict(subject=k, features=fs, mode="subject_only",
                                    frac=frac, tag=tag, **r2))
                if fs == "core" and tag == "" and frac in (0.0, max(fracs)):
                    for j in range(len(yte)):
                        pred_rows.append(dict(subject=k, mode=mode, y=yte[j],
                                              score=pr["score"][j], lo=pr["lo"][j],
                                              hi=pr["hi"][j],
                                              uncertain=pr["uncertain"][j]))
        return out

    print("main model (core) ...")
    rows += run_modes("core", nb, P["calib_fracs"])
    print("eye-state sensitivity (no alpha) ...")
    rows += run_modes("noalpha", nb_ablate, (0.0, 0.48), tag="noalpha")
    print("gain control (relative power) ...")
    sets["rel"] = [normalised(d, "rel", None) for d in data]
    rows += run_modes("rel", nb_ablate, (0.0, 0.48), tag="relpower")
    print("connectivity add-ons ...")
    for fs in EXTRAS:
        rows += run_modes(fs, nb_ablate, (0.48,), tag=f"add_{fs}")
    print("G/B sensitivity ...")
    good = set(info.index[info["Count quality"] == 1])
    not2012 = set(info.index[info["Recording year"] != 2012])
    rows += run_modes("core", nb_ablate, (0.0,), tag="pretrain_good_only",
                      pre_filter=lambda s: s in good)
    rows += run_modes("core", nb_ablate, (0.0,), tag="pretrain_no2012",
                      pre_filter=lambda s: s in not2012)
    res = pd.DataFrame(rows)
    res.to_csv(C.TABLE_DIR / "final_attn_within.csv", index=False)
    preds = pd.DataFrame(pred_rows)
    preds.to_csv(C.TABLE_DIR / "final_attn_predictions.csv", index=False)

    # ---------------- controls --------------------------------------------
    ctrl = []
    for i, d in enumerate(data):
        k = d["subject"]
        row = dict(subject=k)
        # drift: early rest vs late rest, subject-only, core features
        if d["has_drift"]:
            Ztr, ytr, ttr, Zte, yte, _ = normalised(
                d, "feat", cols(names, "core"), "rest_early", "rest_late", "base_drift")
            cm = calib_mask(ttr, 0.48)
            m = EN.AttentionScore(n_boot=5).fit_subject(Ztr[cm], ytr[cm])
            row["auc_drift_rest_vs_rest"] = E.auc(yte, m.predict(Zte)["score"])
        # high-frequency (30-45 Hz) proxy, subject-only
        Ztr, ytr, ttr, Zte, yte, _ = normalised(d, "hf", None)
        cm = calib_mask(ttr, 0.48)
        m = EN.AttentionScore(n_boot=5).fit_subject(Ztr[cm], ytr[cm])
        row["auc_hf_proxy"] = E.auc(yte, m.predict(Zte)["score"])
        # Pope engagement index used directly (higher EI = "more engaged")
        te_r, te_t = d["rest_late"]["test"], d["task"]["test"]
        ei = np.r_[te_r["pope"][te_r["ok"]], te_t["pope"][te_t["ok"]]]
        yy = np.r_[np.ones(te_r["ok"].sum()), np.zeros(te_t["ok"].sum())]
        row["auc_pope"] = E.auc(yy, ei)
        row["pope_rest"], row["pope_task"] = ei[yy == 1].mean(), ei[yy == 0].mean()
        # occipital alpha rest -> task (eye-state check), log power
        row["occ_alpha_change"] = (d["task"]["train"]["occ"].mean()
                                   - d["rest_late"]["train"]["occ"].mean())
        # raw rest-state markers (for G vs B)
        b = d["base"]["train"]["feat"]
        row["rest_logtheta_Fz"] = b[:, names.index("logtheta_Fz")].mean()
        row["rest_logalpha_Pz"] = b[:, names.index("logalpha_Pz")].mean()
        row["totpower_change"] = (d["task"]["train"]["totall"].mean()
                                  - d["rest_late"]["train"]["totall"].mean())
        row["pdc_unstable_frac"] = 1 - d["task"]["train"]["pdc_stable"].mean()
        ctrl.append(row)
    ctrl = pd.DataFrame(ctrl).set_index("subject")

    # ---------------- channel ladder (subject-only, generic band power) -----
    band_sets = {"theta_alpha_beta": ("theta", "alpha", "beta"),
                 "theta_alpha_only": ("theta", "alpha")}
    rungs = {"full": ch, **{r: C.MONTAGES[r] for r in C.ATTN_LADDER_EEGMAT[1:]}}
    rand = {kk: E.random_channel_subsets(ch, kk, P["n_random_sets"])
            for kk in sorted({len(v) for v in rungs.values()} - {len(ch)})}
    lad = []
    gen_sets = [normalised(d, "gen", None) for d in data]
    for i, k in enumerate(subs):
        Ztr, ytr, ttr, Zte, yte, _ = gen_sets[i]
        cm = calib_mask(ttr, 0.48)

        def fit_auc(chans, bands):
            ix = [gnames.index(f"log{b}_{c}") for c in chans for b in bands]
            m = EN.AttentionScore(n_boot=1).fit_subject(Ztr[cm][:, ix], ytr[cm])
            return E.auc(yte, m.predict(Zte[:, ix])["score"])
        for bs, bands in band_sets.items():
            for r, chans in rungs.items():
                lad.append(dict(subject=k, bands=bs, rung=r, n_ch=len(chans),
                                kind="named", auc=fit_auc(chans, bands)))
            for kk, subsets in rand.items():
                for si, chans in enumerate(subsets):
                    lad.append(dict(subject=k, bands=bs, rung=f"random{kk}_{si}",
                                    n_ch=kk, kind="random",
                                    auc=fit_auc(chans, bands)))
    lad = pd.DataFrame(lad)
    lad.to_csv(C.TABLE_DIR / "final_attn_ladder.csv", index=False)

    # ---------------- all-subject model for Brandl / demo ------------------
    S = sets["core"]
    Zall = np.concatenate([s[0] for s in S])
    yall = np.concatenate([s[1] for s in S])
    gall = np.concatenate([np.full(len(s[1]), subs[j]) for j, s in enumerate(S)])
    full = EN.AttentionScore(n_boot=nb).pretrain(Zall, yall, gall)
    joblib.dump(dict(model=full, feature_names=EN.CORE_NAMES,
                     channels=["Fz", "Pz", "C3", "Cz", "C4"], sfreq=SF,
                     note="EEGMAT, rest=focused(1) vs arithmetic=distracted(0), "
                          "features z-scored to subject rest"),
                MODEL_DIR / "final_attention_eegmat.joblib")

    summarise(res, preds, ctrl, lad, info, rej)


# ----------------------------------------------------------------------------
def ladder_md(lad, eight_name):
    md = []
    for bs, L in lad.groupby("bands"):
        md += [f"## Channel ladder (subject-only, per-channel {bs.replace('_', ' ')} power)", "",
               "| set | n ch | median AUC | random sets of same size: median (IQR) | above random median |",
               "|---|---|---|---|---|"]
        named = L[L.kind == "named"].groupby(["rung", "n_ch"]).auc.median()
        rnd = L[L.kind == "random"].groupby(["subject", "n_ch"]).auc.median().reset_index()
        full_auc = named.xs("full", level=0).iloc[0]
        for (r, n), v in sorted(named.items(), key=lambda kv: -kv[0][1]):
            rr = rnd[rnd.n_ch == n].auc
            cmp = (f"{rr.median():.3f} ({rr.quantile(.25):.3f}–{rr.quantile(.75):.3f})"
                   if len(rr) else "–")
            md.append(f"| {r} | {n} | {v:.3f} | {cmp} | "
                      f"{'yes' if len(rr) and v > rr.median() else ('–' if not len(rr) else 'no')} |")
        e8 = named.xs(eight_name, level=0).iloc[0]
        md.append(f"\nFull median AUC {full_auc:.3f}; {eight_name} {e8:.3f}; criterion "
                  f"(within {P['ladder_tol']}): {'met' if e8 >= full_auc - P['ladder_tol'] else 'not met'}.\n")
    return md


def summarise(res, preds, ctrl, lad, info, rej):
    md = ["# Attention score on EEGMAT (final_02)", ""]
    tests = []        # (name, p) for Holm

    def grp(mask):
        return res[mask].set_index("subject")

    main = res[(res.tag == "") & (res.features == "core")]
    md += ["## Learning curve (held-out AUC, last 50% of each recording)", "",
           "| mode | calibration | median AUC | IQR | mean AUC | n ≥ 0.70 / N |",
           "|---|---|---|---|---|---|"]
    for (mode, frac), g in main.groupby(["mode", "frac"]):
        q = g.auc.quantile([.25, .5, .75])
        md.append(f"| {mode} | {frac:.0%} | {q[.5]:.3f} | {q[.25]:.3f}–{q[.75]:.3f} "
                  f"| {g.auc.mean():.3f} | {(g.auc >= P['auc_target']).sum()} / {len(g)} |")
    md.append("")

    md += ["## Group tests (sign-flip randomisation of AUC − 0.5; Wilcoxon)", "",
           "| model | mean AUC − 0.5 | p sign-flip | p Wilcoxon |", "|---|---|---|---|"]
    for mode, frac in (("zero_shot", 0.0), ("calibrated", 0.48), ("subject_only", 0.48)):
        g = main[(main["mode"] == mode) & (main.frac == frac)]
        obs, p = E.sign_flip_test(g.auc)
        pw = stats.wilcoxon(g.auc - 0.5, alternative="greater").pvalue
        tests.append((f"{mode} AUC>0.5", p))
        md.append(f"| {mode} ({frac:.0%}) | {obs:+.3f} | {p:.2g} | {pw:.2g} |")
    md.append("")

    # minimum calibration reaching median AUC >= 0.70
    cal = main[main["mode"].isin(["zero_shot", "calibrated"])].groupby("frac").auc.median()
    ok = cal[cal >= P["auc_target"]]
    md.append(f"**Minimum calibration with median AUC ≥ {P['auc_target']}:** "
              + (f"{ok.index.min():.0%} of each recording" if len(ok) else "not reached")
              + "\n")

    # ---- uncertainty ------------------------------------------------------
    md += ["## Uncertainty / probability calibration (held-out windows, pooled)", "",
           "| model | ECE | Brier | % uncertain | acc. narrow band | acc. wide band |",
           "|---|---|---|---|---|---|"]
    unc_rows = []
    for mode, g in preds.groupby("mode"):
        ece, brier, rel = E.calibration_metrics(g.y, g.score / 100)
        width = g.hi - g.lo
        correct = ((g.score >= 50).astype(int) == g.y)
        nar = correct[width <= width.median()].mean()
        wid = correct[width > width.median()].mean()
        md.append(f"| {mode} | {ece:.3f} | {brier:.3f} | {g.uncertain.mean():.1%} "
                  f"| {nar:.3f} | {wid:.3f} |")
        for r in rel:
            unc_rows.append(dict(mode=mode, bin=r[0], lo=r[1], hi=r[2], n=r[3],
                                 mean_conf=r[4], frac_focused=r[5]))
        unc_rows.append(dict(mode=mode, bin="summary", ece=ece, brier=brier,
                             frac_uncertain=g.uncertain.mean(),
                             acc_narrow=nar, acc_wide=wid))
    pd.DataFrame(unc_rows).to_csv(C.TABLE_DIR / "final_attn_uncertainty.csv", index=False)
    md.append("")

    # ---- controls -----------------------------------------------------------
    cal48 = grp((res.tag == "") & (res.features == "core") &
                (res["mode"] == "calibrated") & (res.frac == 0.48)).auc
    so48 = grp((res.tag == "") & (res.features == "core") &
               (res["mode"] == "subject_only") & (res.frac == 0.48)).auc
    zs = grp((res.tag == "") & (res.features == "core") & (res["mode"] == "zero_shot")).auc
    ctrl = ctrl.join(cal48.rename("auc_calibrated")).join(so48.rename("auc_subject_only"))
    ctrl = ctrl.join(zs.rename("auc_zero_shot"))
    na = grp((res.tag == "noalpha") & (res["mode"] == "calibrated")).auc
    ctrl = ctrl.join(na.rename("auc_noalpha_calibrated"))
    sc = preds[preds["mode"] == "calibrated"].groupby(["subject", "y"]).score.mean().unstack()
    ctrl["score_drop"] = sc[1] - sc[0]
    ctrl = ctrl.join(info[["Count quality", "Recording year", "Age", "Gender",
                           "Number of subtractions"]])
    ctrl.to_csv(C.TABLE_DIR / "final_attn_controls.csv")

    md += ["## Controls", "", "| control | median AUC | compared with | p |", "|---|---|---|---|"]
    d = ctrl.dropna(subset=["auc_drift_rest_vs_rest"])
    p = stats.wilcoxon(d.auc_subject_only, d.auc_drift_rest_vs_rest).pvalue
    tests.append(("rest-vs-task > drift control", p))
    md.append(f"| C-drift: early vs late rest (subject-only) | {d.auc_drift_rest_vs_rest.median():.3f} "
              f"| rest vs task subject-only {d.auc_subject_only.median():.3f} (n={len(d)}) | {p:.2g} |")
    p = stats.wilcoxon(ctrl.auc_subject_only, ctrl.auc_hf_proxy).pvalue
    md.append(f"| C-artifact: 30–45 Hz power (subject-only) | {ctrl.auc_hf_proxy.median():.3f} "
              f"| subject-only {ctrl.auc_subject_only.median():.3f} | {p:.2g} |")
    md.append(f"| C-Pope: β/(α+θ) as score (>0.5 = works) | {ctrl.auc_pope.median():.3f} "
              f"| EI rest {ctrl.pope_rest.mean():.3f} vs task {ctrl.pope_task.mean():.3f} | – |")
    p = stats.wilcoxon(ctrl.auc_calibrated, ctrl.auc_noalpha_calibrated).pvalue
    md.append(f"| C-eyes: no-alpha model (calibrated) | {ctrl.auc_noalpha_calibrated.median():.3f} "
              f"| core calibrated {ctrl.auc_calibrated.median():.3f} | {p:.2g} |")
    rp = grp((res.tag == "relpower") & (res["mode"] == "calibrated")).auc
    ctrl = ctrl.join(rp.rename("auc_relpower_calibrated"))
    p = stats.wilcoxon(ctrl.auc_relpower_calibrated - 0.5, alternative="greater").pvalue
    tests.append(("relative-power model AUC>0.5", p))
    md.append(f"| C-gain: relative-power model (calibrated) | {ctrl.auc_relpower_calibrated.median():.3f} "
              f"| core calibrated {ctrl.auc_calibrated.median():.3f}; AUC>0.5 | {p:.2g} |")
    md.append(f"| C-gain: total 1–40 Hz power change task−rest (log) | "
              f"{ctrl.totpower_change.median():+.2f} | {(ctrl.totpower_change > 0).sum()}/{len(ctrl)} increase | – |")
    md.append(f"| C-eyes: occipital alpha change task−rest (log) | "
              f"{ctrl.occ_alpha_change.median():+.2f} | {(ctrl.occ_alpha_change < 0).sum()}/{len(ctrl)} decrease | – |")
    r, p = stats.spearmanr(ctrl.score_drop, ctrl["Number of subtractions"])
    tests.append(("score drop ~ subtractions", p))
    md.append(f"| Validity: score drop vs. number of subtractions | ρ = {r:+.2f} | Spearman | {p:.2g} |")
    md.append("")

    # ---- G vs B ---------------------------------------------------------------
    g1, g0 = ctrl[ctrl["Count quality"] == 1], ctrl[ctrl["Count quality"] == 0]
    md += ["## Good (G) vs. poor (B) counters", "",
           f"Groups from subject-info.csv: G = {len(g1)}, B = {len(g0)} (README says 24/12).", "",
           "| measure | G median | B median | p (Mann-Whitney) |", "|---|---|---|---|"]
    for col in ("auc_calibrated", "auc_zero_shot", "rest_logtheta_Fz", "rest_logalpha_Pz"):
        p = stats.mannwhitneyu(g1[col], g0[col]).pvalue
        if col == "auc_calibrated":
            tests.append(("AUC G vs B", p))
        md.append(f"| {col} | {g1[col].median():.3f} | {g0[col].median():.3f} | {p:.2g} |")
    import statsmodels.formula.api as smf
    dd = ctrl.rename(columns={"Count quality": "good", "Recording year": "year"})
    dd["year_f"] = "y" + dd["year"].astype(str)      # categorical (patsy C()
    ols = smf.ols("auc_calibrated ~ good + year_f + Age", data=dd).fit()  # clashes w/ config C)
    md.append("")
    md.append(f"OLS auc_calibrated ~ good + year + Age: good β = {ols.params['good']:+.3f} "
              f"(p = {ols.pvalues['good']:.2g}); year terms p = "
              + ", ".join(f"{k}: {v:.2g}" for k, v in ols.pvalues.items() if 'year' in k))
    for tag in ("pretrain_good_only", "pretrain_no2012"):
        s = res[res.tag == tag].set_index("subject").auc
        z = zs.loc[s.index]
        p = stats.wilcoxon(s, z).pvalue
        md.append(f"- Sensitivity {tag}: median zero-shot AUC {s.median():.3f} vs "
                  f"{z.median():.3f} with all subjects (Wilcoxon p = {p:.2g})")
    md.append("")

    # ---- connectivity --------------------------------------------------------
    md += ["## Connectivity add-ons (calibrated 48%, ΔAUC vs core)", "",
           "| candidate | median AUC | median ΔAUC | n improved | p (Wilcoxon) | p Holm |",
           "|---|---|---|---|---|---|"]
    conn = []
    for fs in EXTRAS:
        s = grp(res.tag == f"add_{fs}").auc
        dlt = s - cal48.loc[s.index]
        p = stats.wilcoxon(dlt).pvalue
        conn.append(dict(candidate=fs, median_auc=s.median(), median_delta=dlt.median(),
                         n_improved=int((dlt > 0).sum()), n=len(dlt), p=p))
    conn = pd.DataFrame(conn)
    conn["p_holm"] = E.holm(conn.p)
    conn["pdc_unstable_frac_median"] = ctrl.pdc_unstable_frac.median()
    conn.to_csv(C.TABLE_DIR / "final_attn_connectivity.csv", index=False)
    for r in conn.itertuples():
        md.append(f"| {r.candidate} | {r.median_auc:.3f} | {r.median_delta:+.3f} | "
                  f"{r.n_improved}/{r.n} | {r.p:.2g} | {r.p_holm:.2g} |")
    md.append(f"\nPDC: median fraction of unstable MVAR fits {ctrl.pdc_unstable_frac.median():.1%}; "
              f"MVAR order (BIC) median {int(rej.order.median())}.\n")

    # ---- ladder --------------------------------------------------------------
    md += ladder_md(lad, "eegmat9")

    # ---- Holm across planned group tests --------------------------------------
    ph = E.holm([p for _, p in tests])
    md += ["## Holm-corrected planned tests", "", "| test | p | p Holm |", "|---|---|---|"]
    md += [f"| {n} | {p:.2g} | {q:.2g} |" for (n, p), q in zip(tests, ph)]
    md.append("")
    md.append(f"Preprocessing: rejected windows (>150 µV) total rest {int(rej.rejected_rest_late.sum())}, "
              f"task {int(rej.rejected_task.sum())}, baseline {int(rej.rejected_base.sum())}.")
    (C.TABLE_DIR / "final_numbers_attention.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
