"""Final 03 - movement indicator on PhysioNet EEGMMIDB (executed fist
open/close, runs 3/7/11; N = 105 after excluding S088/S092/S100/S104).

Per subject:
  * training windows (2 s): movement [0.5-2.5] and [2.0-4.0] s after T1/T2
    onset (=1); rest [1.0-3.0] s after T0 onset (=0); z-scored to run 1
    (eyes-open baseline).
  * leave-one-run-out (3 folds).
  * channel ladder 64 -> 16 -> 8 -> 5 -> 4 -> 2 with per-channel log
    theta/mu/beta power + 50 random channel sets per size (AUC).
  * EMG-proxy null: 45-57 Hz power on peripheral channels.
  * detector replay: causal 1-40 Hz filter on the held-out run, 2-s windows
    every 0.25 s, target8 detector -> window AUC, balanced accuracy,
    detection latency after cue and false-positive rate during rest.

Run: ./run.sh scripts/final_03_movement_eegmmidb.py [--jobs 4] [--quick]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import mne
import joblib
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurorehab import config as C                        # noqa: E402
from neurorehab import engagement as EN                   # noqa: E402
from neurorehab import evaluation as E                    # noqa: E402
from neurorehab import features as F                      # noqa: E402
from neurorehab import io_loaders as io                   # noqa: E402
from neurorehab.preprocessing import CausalFilter         # noqa: E402

mne.set_log_level("ERROR")
SF = 160.0
P = C.FINAL
EXCLUDE = {88, 92, 100, 104}
SUBJECTS = [s for s in range(1, 110) if s not in EXCLUDE]
CACHE = C.RESULTS_DIR / "cache" / "final_eegmmidb_v3"
CACHE.mkdir(parents=True, exist_ok=True)
EMG_CHANS = ["FT7", "FT8", "T7", "T8", "T9", "T10", "TP7", "TP8", "Fp1", "Fp2",
             "AF7", "AF8", "F7", "F8", "O1", "O2", "Iz"]
BANDS = ("theta", "mu", "beta")
SIZES = (16, 8, 5, 4, 2)
# Deviation D18: the pre-registered absolute 150 uV threshold rejects ~100%
# of EEGMMIDB windows (typical 2-s peak-to-peak 200-400 uV on the target
# channels after 1-40 Hz filtering - dataset amplitude scale), so EEGMMIDB uses
# a subject-adaptive robust threshold on the analysis (target8) channels.
REJECT_MAD = 5.0


def robust_ok(X, ix):
    p = np.ptp(X[:, ix], axis=-1).max(axis=1)
    med = np.median(p)
    mad = np.median(np.abs(p - med)) * 1.4826 + 1e-30
    return p < med + REJECT_MAD * mad


def _windows(x, ends):
    w = int(round(P["win_s"] * SF))
    return np.stack([x[:, e - w:e] for e in ends if e - w >= 0 and e <= x.shape[1]])


def _events(raw):
    ann = raw.annotations
    return pd.DataFrame(dict(onset=ann.onset, dur=ann.duration, desc=ann.description))


def run_data(s, run):
    raw = io.load_eegmmidb(s, [run]).pick("eeg")
    raw.notch_filter(60.0)
    lp = raw.copy().filter(1.0, 40.0).get_data()
    hf = raw.copy().filter(1.0, None).get_data()
    cz = CausalFilter(SF, len(raw.ch_names), 1.0, 40.0, notch=60.0)(raw.get_data())
    return dict(lp=lp, hf=hf, causal=cz, ev=_events(raw), ch=raw.ch_names)


def train_windows(rd, key):
    ev, x = rd["ev"], rd[key]
    ends, y = [], []
    for r in ev.itertuples():
        if r.desc in ("T1", "T2"):
            for a in (2.5, 4.0):
                if a <= r.dur + 0.05:
                    ends.append(int((r.onset + a) * SF)); y.append(1)
        elif r.desc == "T0":
            ends.append(int((r.onset + 3.0) * SF)); y.append(0)
    keep = [i for i, e in enumerate(ends) if e - int(P["win_s"] * SF) >= 0 and e <= x.shape[1]]
    ends = [ends[i] for i in keep]
    return _windows(x, ends), np.array([y[i] for i in keep]), np.array(ends)


def analyse(s):
    f = CACHE / f"S{s:03d}.joblib"
    if f.exists():
        return joblib.load(f)
    base = io.load_eegmmidb(s, [io.BASELINE_EO]).pick("eeg")
    base.notch_filter(60.0)
    b_lp = base.copy().filter(1.0, 40.0).get_data()
    b_c = CausalFilter(SF, len(base.ch_names), 1.0, 40.0, notch=60.0)(base.get_data())
    ch = base.ch_names
    b_ends = np.arange(int(2 * SF), b_lp.shape[1] + 1, int(1 * SF))
    runs = [run_data(s, r) for r in io.EXEC_RUNS]
    t8 = C.MONTAGES["target8"]
    det = EN.MovementDetector(t8)

    # ---- epoch-level sets (zero-phase) for the ladder ----------------------
    Xs, ys, gs, Hs = [], [], [], []
    t8ix = [ch.index(c) for c in t8]
    n_rej = 0
    for gi, rd in enumerate(runs):
        X, y, e = train_windows(rd, "lp")
        Xh = _windows(rd["hf"], e)
        ok = robust_ok(X, t8ix)
        n_rej += int((~ok).sum())
        Xs.append(X[ok]); ys.append(y[ok]); gs.append(np.full(ok.sum(), gi)); Hs.append(Xh[ok])
    X, y, g, Xh = map(np.concatenate, (Xs, ys, gs, Hs))
    Gall, gnames = EN.generic_bandpower(X, SF, ch, ch, BANDS)
    Gb = EN.generic_bandpower(_windows(b_lp, b_ends), SF, ch, ch, BANDS)[0]
    Z = EN.Baseline().fit(Gb)(Gall)
    emg_ix = [ch.index(c) for c in EMG_CHANS if c in ch]
    Zemg = F.emg_proxy_logpower(Xh[:, emg_ix], SF, (45.0, 57.0))

    def cv_auc(M):
        a = []
        for k in range(3):
            tr, te = g != k, g == k
            m = EN.AttentionScore(n_boot=1).fit_subject(M[tr], y[tr])
            a.append(E.auc(y[te], m.predict(M[te])["score"]))
        return float(np.nanmean(a))

    def ix(chans):
        return [gnames.index(f"log{b}_{c}") for c in chans for b in BANDS]
    rungs = {"full": ch, **{r: C.MONTAGES[r] for r in C.MOVE_LADDER[1:]}}
    lad = [dict(subject=s, rung=r, n_ch=len(cs), kind="named", auc=cv_auc(Z[:, ix(cs)]))
           for r, cs in rungs.items()]
    rng = np.random.default_rng(C.RANDOM_STATE + s)
    for k in SIZES:
        for si, cs in enumerate(E.random_channel_subsets(ch, k, P["n_random_sets"], rng=rng)):
            lad.append(dict(subject=s, rung=f"random{k}_{si}", n_ch=k, kind="random",
                            auc=cv_auc(Z[:, ix(cs)])))
    res = dict(subject=s, auc_emg_proxy=cv_auc(Zemg), n_windows=len(y),
               n_rejected=n_rej,
               n_move=int(y.sum()))

    # ---- detector replay on held-out run (causal) --------------------------
    Gb_c = det.features(_windows(b_c, b_ends), SF, ch)
    bl = EN.Baseline().fit(Gb_c)
    tr_sets = []
    for rd in runs:
        Xc, yc, _ = train_windows(rd, "causal")
        tr_sets.append((bl(det.features(Xc, SF, ch)), yc))
    step = int(P["online_step_s"] * SF)
    rep, lat, timelines = [], [], {}
    for k, rd in enumerate(runs):
        Ztr = np.concatenate([tr_sets[j][0] for j in range(3) if j != k])
        ytr = np.concatenate([tr_sets[j][1] for j in range(3) if j != k])
        det.fit(Ztr, ytr)
        x = rd["causal"]
        ends = np.arange(int(P["win_s"] * SF), x.shape[1] + 1, step)
        pm = det.proba(bl(det.features(_windows(x, ends), SF, ch)))
        t = ends / SF
        ev = rd["ev"]
        # window labels: 1 = window lies entirely inside a movement, 0 =
        # entirely inside rest (>= 1 s after rest onset, skips beta rebound),
        # -1 = straddles a transition (ambiguous, excluded from AUC/accuracy)
        lab = np.full(len(t), -1)
        w = P["win_s"]
        for r in ev.itertuples():
            inside = (t - w >= r.onset - 1e-9) & (t <= r.onset + r.dur + 1e-9)
            if r.desc in ("T1", "T2"):
                lab[inside] = 1
                after = np.where((t >= r.onset) & (t <= r.onset + r.dur + 1.0) & (pm > 0.5))[0]
                lat.append(dict(subject=s, run=io.EXEC_RUNS[k], onset=r.onset,
                                latency_s=(t[after[0]] - r.onset) if len(after) else np.nan))
            else:
                lab[(t - w >= r.onset + 1.0 - 1e-9) & (t <= r.onset + r.dur + 1e-9)] = 0
        clean = lab >= 0
        rest_mask = lab == 0
        # causal 1-s moving average (4 updates) = what the display would use
        ps = np.convolve(pm, np.ones(4) / 4)[:len(pm)]
        rep.append(dict(subject=s, run=io.EXEC_RUNS[k], auc=E.auc(lab[clean], pm[clean]),
                        bacc=balanced_accuracy_score(lab[clean], (pm[clean] > 0.5).astype(int)),
                        frac_ambiguous=float((~clean).mean()),
                        fp_rate_rest=float((pm[rest_mask] > 0.5).mean()),
                        auc_smooth=E.auc(lab[clean], ps[clean]),
                        bacc_smooth=balanced_accuracy_score(lab[clean], (ps[clean] > 0.5).astype(int)),
                        fp_rate_rest_smooth=float((ps[rest_mask] > 0.5).mean())))
        timelines[io.EXEC_RUNS[k]] = dict(t=t, p_move=pm, p_move_smooth=ps, label=lab,
                                          ev=ev.to_dict("list"))
    out = dict(res=res, ladder=lad, replay=rep, latency=lat, timelines=timelines)
    joblib.dump(out, f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    subs = SUBJECTS[:6] if a.quick else SUBJECTS
    outs = Parallel(n_jobs=a.jobs, verbose=5)(delayed(analyse)(s) for s in subs)
    res = pd.DataFrame([o["res"] for o in outs])
    lad = pd.DataFrame([r for o in outs for r in o["ladder"]])
    rep = pd.DataFrame([r for o in outs for r in o["replay"]])
    lat = pd.DataFrame([r for o in outs for r in o["latency"]])
    for name, df in (("res", res), ("ladder", lad), ("replay", rep), ("latency", lat)):
        df.to_csv(C.TABLE_DIR / f"final_move_{name}.csv", index=False)

    md = ["# Movement indicator on EEGMMIDB (final_03)", "",
          f"N = {len(res)} subjects; leave-one-run-out (3 runs).", ""]
    rs = rep.groupby("subject").mean(numeric_only=True)
    md += ["## Detector replay (target8, causal filter, 2 s window, 4 Hz updates)", "",
           f"- Window AUC: median {rs.auc.median():.3f} (IQR {rs.auc.quantile(.25):.3f}–{rs.auc.quantile(.75):.3f})",
           f"- Balanced accuracy: median {rs.bacc.median():.3f}",
           f"- False-positive rate during rest: median {rs.fp_rate_rest.median():.1%}",
           f"- With 1-s display smoothing: AUC {rs.auc_smooth.median():.3f}, balanced accuracy "
           f"{rs.bacc_smooth.median():.3f}, false positives at rest {rs.fp_rate_rest_smooth.median():.1%}",
           f"- Movements detected within the movement + 1 s: {lat.latency_s.notna().mean():.1%}; "
           f"detection latency after cue: median {lat.latency_s.median():.2f} s "
           f"(IQR {lat.latency_s.quantile(.25):.2f}–{lat.latency_s.quantile(.75):.2f})",
           f"- EMG-proxy null (45–57 Hz, peripheral, epochs): median AUC {res.auc_emg_proxy.median():.3f}", ""]
    named = lad[lad.kind == "named"].groupby(["rung", "n_ch"]).auc.median()
    rnd = lad[lad.kind == "random"].groupby(["subject", "n_ch"]).auc.median().reset_index()
    full_auc = named.xs("full", level=0).iloc[0]
    md += ["## Channel ladder (per-channel θ/mu/β power, leave-one-run-out AUC)", "",
           "| set | n ch | median AUC | random sets same size: median (IQR) | above random |",
           "|---|---|---|---|---|"]
    for (r, n), v in sorted(named.items(), key=lambda kv: -kv[0][1]):
        rr = rnd[rnd.n_ch == n].auc
        cmp = f"{rr.median():.3f} ({rr.quantile(.25):.3f}–{rr.quantile(.75):.3f})" if len(rr) else "–"
        md.append(f"| {r} | {n} | {v:.3f} | {cmp} | "
                  f"{'yes' if len(rr) and v > rr.median() else ('–' if not len(rr) else 'no')} |")
    t8 = named.xs("target8", level=0).iloc[0]
    md.append(f"\nFull {full_auc:.3f}; target8 {t8:.3f}; criterion (within {P['ladder_tol']}): "
              f"{'met' if t8 >= full_auc - P['ladder_tol'] else 'not met'}.")
    (C.TABLE_DIR / "final_numbers_movement.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
