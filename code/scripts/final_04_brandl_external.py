"""Final 04 - external test on Brandl & Blankertz 2020 (motor imagery under
distraction; 16 participants, 63 channels, exact target8 available).

'Focused' = clean MI trials (1); 'distracted' = MI under a secondary task (0).
Main distractors (README D14): news, flicker, stimulation. Reported
separately as known confounds: eyes (eye closure -> alpha), numbers
(visual search + reading aloud -> EMG).

Windows: two 2-s windows per trial, ending 2.5 s and 4.5 s after the cue.
Split: per class, blocks in time order; first half of the blocks =
calibration, second half = test (no block is split).
Models: zero-shot (EEGMAT model from final_02, z-scored to Brandl eyes-open
rest), calibrated (Platt on calibration blocks), subject-only, EMG proxy
(55-95 Hz, peripheral), connectivity add-ons (subject-only, Delta-AUC vs core),
channel ladder (clean vs pooled main distractors).

Run: ./run.sh scripts/final_04_brandl_external.py [--jobs 4]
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
from scipy import signal, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurorehab import config as C                        # noqa: E402
from neurorehab import engagement as EN                   # noqa: E402
from neurorehab import evaluation as E                    # noqa: E402
from neurorehab import features as F                      # noqa: E402
from neurorehab.brandl import load_brandl                 # noqa: E402

mne.set_log_level("ERROR")
SF = 250.0
P = C.FINAL
MAIN = ["news", "flicker", "stimulation"]
CONFOUND = ["eyes", "numbers"]
EXTRAS = ("fz_alpha", "wpli", "imcoh", "pdc")
CAND = {"fz_alpha": "logalpha_Fz", "wpli": "wpli_", "imcoh": "imcoh_", "pdc": "pdc_"}
EMG_CHANS = ["Fp1", "Fp2", "AF3", "AF4", "F9", "F10", "T7", "T8", "CFC7",
             "CFC8", "CCP7", "CCP8", "O1", "O2"]
SIZES = (16, 8, 5, 4, 2)
CACHE = C.RESULTS_DIR / "cache" / "final_brandl"
CACHE.mkdir(parents=True, exist_ok=True)
REJECT_MAD = 5.0


def _cut(x, ends, win):
    w = int(round(win * SF))
    return np.stack([x[:, e - w:e] for e in ends])


def eyes_open_code(x, ev, ch):
    """Rest markers 14/15: the eyes-open one has the lower occipital alpha."""
    occ = [ch.index(c) for c in ("O1", "O2", "Oz") if c in ch]
    a = {}
    for code in (14, 15):
        ons = ev[ev.code == code].onset.to_numpy()
        segs = [x[occ, int(o * SF) + 250:int(o * SF) + 250 + int(12 * SF)] for o in ons]
        f, Pw = signal.welch(np.stack(segs), fs=SF, nperseg=int(SF), axis=-1)
        a[code] = Pw[..., (f >= 8) & (f < 12)].mean()
    return min(a, key=a.get)


def prep(pp):
    f = CACHE / f"pp{pp}.joblib"
    if f.exists():
        return joblib.load(f)
    raw, ev = load_brandl(pp, "feedback")
    rraw, rev = load_brandl(pp, "rest")
    ch = raw.ch_names
    lp = raw.copy().notch_filter([50.0, 100.0]).filter(1.0, 40.0).get_data()
    hf = raw.copy().notch_filter([50.0, 100.0]).filter(1.0, None).get_data()
    rl = rraw.copy().notch_filter([50.0, 100.0]).filter(1.0, 40.0).get_data()
    eo = eyes_open_code(rl, rev, ch)
    # baseline windows: 2 s, from 1 s after each eyes-open rest cue (15 s each)
    b_ends = [int((o + a) * SF) for o in rev[rev.code == eo].onset for a in (3, 5, 7, 9, 11, 13, 15)
              if int((o + a) * SF) <= rl.shape[1]]
    Xb = _cut(rl, b_ends, 2.0)
    Xb4 = _cut(rl, [e for e in b_ends if e >= 4 * SF], 4.0)
    ev = ev.reset_index(drop=True)
    on = (ev.onset.to_numpy() * SF).astype(int)
    rows, ends, ends4 = [], [], []
    for i, o in enumerate(on):
        if o + int(4.5 * SF) > lp.shape[1]:
            continue
        for a in (2.5, 4.5):
            e = o + int(a * SF)
            if True:
                rows.append(dict(trial=i, block=ev.block[i], task=ev.task[i], end_s=e / SF))
                ends.append(e)
                ends4.append(o + int(4.5 * SF))      # PDC: [0.5, 4.5] s of the trial
    meta = pd.DataFrame(rows)
    X2, X4, Xh = _cut(lp, ends, 2.0), _cut(lp, ends4, 4.0), _cut(hf, ends, 2.0)
    t8 = [ch.index(c) for c in C.MONTAGES["target8"]]
    pt = np.ptp(X2[:, t8], axis=-1).max(1)
    med = np.median(pt)
    meta["ok"] = pt < med + REJECT_MAD * 1.4826 * np.median(np.abs(pt - med))
    order = F.var_order_bic(Xb4[:, [ch.index(c) for c in EN.PDC_CHANS]])
    feat, names = EN.score_features(X2, SF, ch, extras=EXTRAS, X_long=X4, var_order=order)
    fb, _ = EN.score_features(Xb, SF, ch, extras=EXTRAS,
                              X_long=_cut(rl, [max(e, int(4 * SF)) for e in b_ends], 4.0),
                              var_order=order)
    gen, gnames = EN.generic_bandpower(X2, SF, ch, ch)
    gb, _ = EN.generic_bandpower(Xb, SF, ch, ch)
    emg_ix = [ch.index(c) for c in EMG_CHANS if c in ch]
    emg = F.emg_proxy_logpower(Xh[:, emg_ix], SF, (55.0, 95.0))
    out = dict(pp=pp, ch=ch, meta=meta, feat=feat, fbase=fb, names=names, gen=gen,
               gbase=gb, gnames=gnames, emg=emg, order=order, eo_code=eo)
    joblib.dump(out, f)
    return out


def split(meta, dist):
    """calibration / test masks: first / second half of each class's blocks."""
    m = meta.ok & meta.task.isin(["clean", dist])
    cal = np.zeros(len(meta), bool)
    for t in ("clean", dist):
        blocks = meta[m & (meta.task == t)].sort_values("end_s").block.unique()
        first = set(blocks[: len(blocks) // 2])
        cal |= (m & (meta.task == t) & meta.block.isin(first)).to_numpy()
    te = m.to_numpy() & ~cal
    y = (meta.task == "clean").astype(int).to_numpy()
    return cal, te, y


def analyse(d, eegmat):
    meta, names = d["meta"], d["names"]
    core = [names.index(n) for n in EN.CORE_NAMES]
    bl = EN.Baseline().fit(d["fbase"])
    Zall = bl(d["feat"])
    Gz = EN.Baseline().fit(d["gbase"])(d["gen"])
    rows = []
    for dist in MAIN + CONFOUND:
        cal, te, y = split(meta, dist)
        r = dict(pp=d["pp"], distractor=dist, n_cal=int(cal.sum()), n_test=int(te.sum()))
        zs = eegmat["model"]
        r["auc_zero_shot"] = E.auc(y[te], zs.predict(Zall[te][:, core])["score"])
        cm = copy.deepcopy(zs).calibrate(Zall[cal][:, core], y[cal])
        pr = cm.predict(Zall[te][:, core])
        r["auc_calibrated"] = E.auc(y[te], pr["score"])
        r["frac_uncertain_calibrated"] = float(pr["uncertain"].mean())
        so = EN.AttentionScore(n_boot=20).fit_subject(Zall[cal][:, core], y[cal])
        r["auc_subject_only"] = E.auc(y[te], so.predict(Zall[te][:, core])["score"])
        em = EN.AttentionScore(n_boot=1).fit_subject(d["emg"][cal], y[cal])
        r["auc_emg_proxy"] = E.auc(y[te], em.predict(d["emg"][te])["score"])
        for x in EXTRAS:
            ix = core + [i for i, n in enumerate(names) if n.startswith(CAND[x])]
            m = EN.AttentionScore(n_boot=20).fit_subject(Zall[cal][:, ix], y[cal])
            r[f"auc_subject_only_add_{x}"] = E.auc(y[te], m.predict(Zall[te][:, ix])["score"])
        rows.append(r)
    # ---- ladder: clean vs pooled main distractors --------------------------
    ch, gn = d["ch"], d["gnames"]
    meta2 = meta.copy()
    meta2["task2"] = np.where(meta2.task.isin(MAIN), "dist", meta2.task)
    cal, te, y = split(meta2.assign(task=meta2.task2), "dist")
    avail = lambda cs: [c for c in cs if c in ch]   # noqa: E731
    rungs = {"full": ch, **{r: avail(C.MONTAGES[r]) for r in C.ATTN_LADDER_BRANDL[1:]}}
    rng = np.random.default_rng(C.RANDOM_STATE + d["pp"])
    rand = {k: E.random_channel_subsets(ch, k, P["n_random_sets"], rng=rng) for k in SIZES}
    lad = []
    for bs, bands in (("theta_alpha_beta", ("theta", "alpha", "beta")),
                      ("theta_alpha_only", ("theta", "alpha"))):
        def fa(cs):
            ix = [gn.index(f"log{b}_{c}") for c in cs for b in bands]
            m = EN.AttentionScore(n_boot=1).fit_subject(Gz[cal][:, ix], y[cal])
            return E.auc(y[te], m.predict(Gz[te][:, ix])["score"])
        for r, cs in rungs.items():
            lad.append(dict(pp=d["pp"], bands=bs, rung=r, n_ch=len(cs), kind="named", auc=fa(cs)))
        for k, subsets in rand.items():
            for si, cs in enumerate(subsets):
                lad.append(dict(pp=d["pp"], bands=bs, rung=f"random{k}_{si}", n_ch=k,
                                kind="random", auc=fa(cs)))
    return rows, lad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    pps = [p for p in range(1, 17) if (C.BRANDL_DIR / f"pp{p}.mat").exists()]
    data = Parallel(n_jobs=a.jobs, verbose=5)(delayed(prep)(p) for p in pps)
    eegmat = joblib.load(C.RESULTS_DIR / "models" / "final_attention_eegmat.joblib")
    outs = Parallel(n_jobs=a.jobs, verbose=5)(delayed(analyse)(d, eegmat) for d in data)
    res = pd.DataFrame([r for o in outs for r in o[0]])
    lad = pd.DataFrame([r for o in outs for r in o[1]]).rename(columns={"pp": "subject"})
    res.to_csv(C.TABLE_DIR / "final_brandl_results.csv", index=False)
    lad.to_csv(C.TABLE_DIR / "final_brandl_ladder.csv", index=False)
    log = pd.DataFrame([dict(pp=d["pp"], n_windows=len(d["meta"]),
                             n_rejected=int((~d["meta"].ok).sum()), mvar_order=d["order"],
                             eyes_open_code=d["eo_code"]) for d in data])
    log.to_csv(C.TABLE_DIR / "final_brandl_preproc_log.csv", index=False)

    md = ["# External test on Brandl & Blankertz 2020 (final_04)", "",
          f"N = {res.pp.nunique()}; focused = clean MI, distracted = MI + secondary task; "
          "test = second half of the blocks.", "",
          "| distractor | zero-shot | calibrated | subject-only | EMG proxy | n subj. calibrated ≥ 0.70 | p calibrated > 0.5 (sign-flip) |",
          "|---|---|---|---|---|---|---|"]
    ps = []
    for dist in MAIN + CONFOUND:
        g = res[res.distractor == dist]
        _, p = E.sign_flip_test(g.auc_calibrated)
        if dist in MAIN:
            ps.append(p)
        md.append(f"| {dist}{' (confound)' if dist in CONFOUND else ''} | {g.auc_zero_shot.median():.3f} "
                  f"| {g.auc_calibrated.median():.3f} | {g.auc_subject_only.median():.3f} "
                  f"| {g.auc_emg_proxy.median():.3f} | {(g.auc_calibrated >= .7).sum()}/{len(g)} | {p:.2g} |")
    ph = E.holm(ps)
    md.append("\nHolm-corrected p (calibrated, main distractors): "
              + ", ".join(f"{d}: {q:.2g}" for d, q in zip(MAIN, ph)) + "\n")
    md += ["## Connectivity add-ons on Brandl (subject-only, ΔAUC vs core; main distractors pooled over subjects × distractors)", "",
           "| candidate | median ΔAUC | n improved / N |", "|---|---|---|"]
    g = res[res.distractor.isin(MAIN)]
    conn = []
    for x in EXTRAS:
        dl = g[f"auc_subject_only_add_{x}"] - g.auc_subject_only
        conn.append(dict(candidate=x, median_delta=dl.median(), n_improved=int((dl > 0).sum()), n=len(dl)))
        md.append(f"| {x} | {dl.median():+.3f} | {(dl > 0).sum()}/{len(dl)} |")
    pd.DataFrame(conn).to_csv(C.TABLE_DIR / "final_brandl_connectivity.csv", index=False)
    md.append("")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from final_02_attention_eegmat import ladder_md    # noqa: E402
    md += [l.replace("## Channel ladder", "## Channel ladder (clean vs news/flicker/stimulation)")
           for l in ladder_md(lad, "target8")]
    md.append(f"Rejected windows (robust rule, target8): {int(log.n_rejected.sum())} of {int(log.n_windows.sum())}.")
    (C.TABLE_DIR / "final_numbers_brandl.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
