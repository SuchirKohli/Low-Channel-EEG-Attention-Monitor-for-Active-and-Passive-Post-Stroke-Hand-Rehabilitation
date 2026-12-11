"""Final 05 - demo streams for the UI, replayed from REAL public EEG.

Writes to results/demo/:
  attention_eegmat_S<k>.csv/.json  one EEGMAT subject replayed online: causal
        1-40 Hz filter, 2-s window every 0.25 s, attention score from a model
        pre-trained on the other 35 subjects and Platt-calibrated on this
        subject's calibration windows (first 48% of each recording).
  movement_eegmmidb_S<k>.csv/.json one EEGMMIDB run (run 3) replayed: the
        movement detector trained on the subject's other two runs (final_03).
  demo_session.csv/.json  a scripted 3-min session COMPOSITED from the two real
        streams above (no public dataset has attention + movement together).
  ../tables/final_numbers_demo.md  update latency + which subjects were used.

Subjects are chosen as the ones whose held-out AUC is closest to the group
median (not the best), so the demo is representative.

Run: ./run.sh scripts/final_05_demo_stream.py [--live]
     --live : after writing the files, stream demo_session over LSL
              (stream 'NeuroRehabScore', 5 channels, 4 Hz) in real time.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import mne
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from neurorehab import config as C                        # noqa: E402
from neurorehab import engagement as EN                   # noqa: E402
from neurorehab.preprocessing import CausalFilter         # noqa: E402
import final_02_attention_eegmat as A                      # noqa: E402

mne.set_log_level("ERROR")
P = C.FINAL
OUT = C.RESULTS_DIR / "demo"
OUT.mkdir(parents=True, exist_ok=True)
SF = 250.0
STEP = P["online_step_s"]
COLS = ["t_s", "attention_0_100", "attention_lo", "attention_hi", "uncertain",
        "attention_raw", "moving", "p_move", "condition_label", "segment",
        "latency_ms"]


def smooth(x, n):
    """Causal moving average over the last n samples."""
    x = np.asarray(x, float)
    c = np.cumsum(np.r_[0, x])
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(0, idx - n)
    return (c[idx] - c[lo]) / (idx - lo)


def pick_median_subject(df, col, key, q=0.5):
    med = df[col].quantile(q)
    return int(df.iloc[(df[col] - med).abs().argsort().iloc[0]][key])


# ----------------------------------------------------------------------------
def attention_stream(q=0.5, suffix=""):
    res = pd.read_csv(C.TABLE_DIR / "final_attn_within.csv")
    cal = res[(res.tag.isna()) & (res.features == "core") &
              (res["mode"] == "calibrated") & (res.frac == 0.48)]
    k = pick_median_subject(cal, "auc", "subject", q)
    # pre-train on the other 35 subjects (cached features, as in final_02)
    data = [A.subject_data(j) for j in range(36)]
    idx = A.cols(data[0]["names"], "core")
    sets = [A.normalised(d, "feat", idx) for d in data]
    others = [j for j in range(36) if j != k]
    model = EN.AttentionScore(n_boot=P["n_boot"], seed=C.RANDOM_STATE + k).pretrain(
        np.concatenate([sets[j][0] for j in others]),
        np.concatenate([sets[j][1] for j in others]),
        np.concatenate([np.full(len(sets[j][1]), j) for j in others]))

    # online replay: causal filter per recording, windows every 0.25 s
    def causal(part):
        raw = mne.io.read_raw_edf(C.EEGMAT_DIR / f"Subject{k:02d}_{part}.edf", preload=True)
        raw.rename_channels(lambda c: c.replace("EEG ", "").replace("ECG ", ""))
        raw.pick([c for c in raw.ch_names if c not in ("A2-A1", "ECG")])
        raw.resample(SF)
        x = CausalFilter(SF, len(raw.ch_names), 1.0, 40.0, notch=50.0)(raw.get_data())
        return x, raw.ch_names
    rest, ch = causal(1)
    task, _ = causal(2)
    L = int(A.SEG_S * SF)
    base, rest = rest[:, :rest.shape[1] - L], rest[:, rest.shape[1] - L:]
    task = task[:, :L]
    w = int(P["win_s"] * SF)
    be = np.arange(int(4 * SF), base.shape[1] + 1, int(0.5 * SF))
    fb = EN.score_features(np.stack([base[:, e - w:e] for e in be]), SF, ch)[0]
    bl = EN.Baseline().fit(fb)
    rows = []
    for seg, x, lab, t0 in (("rest", rest, "rest (focused)", 0.0),
                            ("task", task, "arithmetic (distracted)", A.SEG_S)):
        ends = np.arange(w, x.shape[1] + 1, int(STEP * SF))
        for e in ends:
            rows.append(dict(seg=seg, x=x[:, e - w:e], t_rel=e / SF, t_s=t0 + e / SF,
                             condition_label=lab))
    # calibration: windows ending <= 29 s of each recording
    t_rel = np.array([r["t_rel"] for r in rows])
    calm = t_rel <= A.SEG_S * (1 - P["test_frac"]) - P["gap_s"]
    Zc = bl(EN.score_features(np.stack([rows[i]["x"] for i in np.where(calm)[0]]), SF, ch)[0])
    yc = np.array([1 if rows[i]["seg"] == "rest" else 0 for i in np.where(calm)[0]])
    model = copy.deepcopy(model).calibrate(Zc, yc)
    out, lat = [], []
    for r in rows:
        t = time.perf_counter()
        z = bl(EN.score_features(r["x"][None], SF, ch)[0])
        pr = model.predict(z)
        lat.append((time.perf_counter() - t) * 1000)
        seg = ("calibration" if r["t_rel"] <= A.SEG_S * (1 - P["test_frac"]) - P["gap_s"]
               else ("test" if r["t_rel"] >= A.SEG_S * (1 - P["test_frac"]) + P["win_s"] else "gap"))
        out.append(dict(t_s=round(r["t_s"], 2), attention_raw=pr["score"][0],
                        lo_raw=pr["lo"][0], hi_raw=pr["hi"][0], moving=0, p_move=np.nan,
                        condition_label=r["condition_label"], segment=seg,
                        latency_ms=lat[-1]))
    df = pd.DataFrame(out)
    n = int(P["smooth_s"] / STEP)
    df["attention_0_100"] = smooth(df.attention_raw, n)
    df["attention_lo"] = smooth(df.lo_raw, n)
    df["attention_hi"] = smooth(df.hi_raw, n)
    df["uncertain"] = ((df.attention_lo < 50) & (df.attention_hi > 50)).astype(int)
    df = df[COLS].round(3)
    name = f"attention_eegmat_S{k:02d}{suffix}"
    df.to_csv(OUT / f"{name}.csv", index=False)
    df.to_json(OUT / f"{name}.json", orient="records", indent=1)
    test = df[df.segment == "test"]
    from neurorehab.evaluation import auc
    info = dict(subject=k, auc_this_replay_test=auc((test.condition_label.str.startswith("rest")).astype(int),
                                                    test.attention_raw),
                auc_group_median=float(cal.auc.median()),
                latency_ms_median=float(np.median(lat)), latency_ms_p95=float(np.percentile(lat, 95)))
    return df, info


# ----------------------------------------------------------------------------
def movement_stream():
    rep = pd.read_csv(C.TABLE_DIR / "final_move_replay.csv")
    r3 = rep[rep.run == 3]
    s = pick_median_subject(r3, "auc", "subject")
    cache = joblib.load(C.RESULTS_DIR / "cache" / "final_eegmmidb_v3" / f"S{s:03d}.joblib")
    tl = cache["timelines"][3]
    ev = pd.DataFrame(tl["ev"])
    lab = []
    for t in tl["t"]:
        m = ev[(ev.onset <= t) & (t < ev.onset + ev.dur)]
        d = m.desc.iloc[0] if len(m) else "T0"
        lab.append({"T0": "rest", "T1": "left fist open/close", "T2": "right fist open/close"}[d])
    # latency of one movement update (features on target8 + LDA)
    from neurorehab import io_loaders as io
    raw = io.load_eegmmidb(s, [3]).pick("eeg")
    x = CausalFilter(160.0, len(raw.ch_names), 1.0, 40.0, notch=60.0)(raw.get_data())
    det = EN.MovementDetector(C.MONTAGES["target8"])
    Z = det.features(np.stack([x[:, e - 320:e] for e in range(320, 3000, 40)]), 160.0, raw.ch_names)
    det.fit(Z, (np.arange(len(Z)) % 2))
    lat = []
    for e in range(320, x.shape[1], 40):
        t = time.perf_counter()
        det.proba(det.features(x[None, :, e - 320:e], 160.0, raw.ch_names))
        lat.append((time.perf_counter() - t) * 1000)
    df = pd.DataFrame(dict(t_s=np.round(tl["t"], 2), attention_0_100=np.nan, attention_lo=np.nan,
                           attention_hi=np.nan, uncertain=np.nan, attention_raw=np.nan,
                           moving=(tl["p_move_smooth"] > 0.5).astype(int),
                           p_move=np.round(tl["p_move_smooth"], 3), condition_label=lab,
                           segment="test (held-out run)", latency_ms=np.nan))
    name = f"movement_eegmmidb_S{s:03d}"
    df.to_csv(OUT / f"{name}.csv", index=False)
    df.to_json(OUT / f"{name}.json", orient="records", indent=1)
    info = dict(subject=s, auc_run3=float(r3[r3.subject == s].auc.iloc[0]),
                auc_group_median=float(r3.auc.median()),
                latency_ms_median=float(np.median(lat)), latency_ms_p95=float(np.percentile(lat, 95)))
    return df, info


# ----------------------------------------------------------------------------
def demo_session(att, mov, suffix=""):
    """Composite: 0-30 s rest | 30-90 focused exercise | 90-150 distracted
    exercise | 150-180 focused exercise. Attention values come from the TEST
    part of the real attention replay (rest windows for rest/focused, arithmetic
    windows for distracted); movement values from the real EEGMMIDB replay
    (its rest windows for 'rest', its natural rest/move cycle for exercise)."""
    n_per = lambda sec: int(sec / STEP)      # noqa: E731
    a_foc = att[(att.segment == "test") & att.condition_label.str.startswith("rest")]
    a_dis = att[(att.segment == "test") & att.condition_label.str.startswith("arith")]
    m_rest = mov[mov.condition_label == "rest"]
    plan = [("rest", 30, a_foc, m_rest), ("focused exercise", 60, a_foc, mov),
            ("distracted exercise", 60, a_dis, mov), ("focused exercise", 30, a_foc, mov)]
    rows, t = [], 0.0
    off_a = {id(a_foc): 0, id(a_dis): 0}
    off_m = {id(m_rest): 0, id(mov): 0}
    for label, sec, A_, M_ in plan:
        for i in range(n_per(sec)):
            ra = A_.iloc[(off_a[id(A_)] + i) % len(A_)]
            rm = M_.iloc[(off_m[id(M_)] + i) % len(M_)]
            t += STEP
            rows.append(dict(t_s=round(t, 2), attention_0_100=ra.attention_0_100,
                             attention_lo=ra.attention_lo, attention_hi=ra.attention_hi,
                             uncertain=ra.uncertain, attention_raw=ra.attention_raw,
                             moving=0 if label == "rest" else rm.moving,
                             p_move=rm.p_move, condition_label=label,
                             segment="composited", latency_ms=ra.latency_ms,
                             source_attention=f"EEGMAT {ra.condition_label} t={ra.t_s}",
                             source_movement=f"EEGMMIDB {rm.condition_label} t={rm.t_s}"))
        off_a[id(A_)] += n_per(sec)
        off_m[id(M_)] += n_per(sec)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"demo_session{suffix}.csv", index=False)
    df.to_json(OUT / f"demo_session{suffix}.json", orient="records", indent=1)
    return df


def live(df):
    from pylsl import StreamInfo, StreamOutlet
    info = StreamInfo("NeuroRehabScore", "Score", 5, 1 / STEP, "float32", "nrscore01")
    chans = info.desc().append_child("channels")
    for n in ("attention_0_100", "attention_lo", "attention_hi", "uncertain", "moving"):
        chans.append_child("channel").append_child_value("label", n)
    out = StreamOutlet(info)
    print("streaming NeuroRehabScore at 4 Hz; Ctrl-C to stop")
    t0 = time.perf_counter()
    for i, r in enumerate(df.itertuples()):
        out.push_sample([r.attention_0_100, r.attention_lo, r.attention_hi,
                         float(r.uncertain), float(r.moving)])
        time.sleep(max(0.0, t0 + (i + 1) * STEP - time.perf_counter()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    att, ia = attention_stream()
    mov, im = movement_stream()
    ses = demo_session(att, mov)
    att_u, iu = attention_stream(0.75, "_upper_quartile")
    demo_session(att_u, mov, "_upper_quartile")
    md = ["# Demo streams (final_05)", "",
          f"- Attention replay: EEGMAT Subject{ia['subject']:02d} (held-out AUC closest to the group "
          f"median {ia['auc_group_median']:.3f}); AUC on this online replay's test part "
          f"{ia['auc_this_replay_test']:.3f}.",
          f"- Upper-quartile example (illustration only): EEGMAT Subject{iu['subject']:02d}, "
          f"replay test AUC {iu['auc_this_replay_test']:.3f} -> attention_eegmat_S{iu['subject']:02d}_upper_quartile, "
          f"demo_session_upper_quartile.",
          f"- Movement replay: EEGMMIDB S{im['subject']:03d} run 3 (AUC {im['auc_run3']:.3f}; group "
          f"median {im['auc_group_median']:.3f}).",
          f"- Update compute time, attention (5 ch features + 50-model ensemble): median "
          f"{ia['latency_ms_median']:.1f} ms, p95 {ia['latency_ms_p95']:.1f} ms.",
          f"- Update compute time, movement (8 ch): median {im['latency_ms_median']:.2f} ms, "
          f"p95 {im['latency_ms_p95']:.2f} ms.",
          f"- Total per 0.25 s update: ≈ {ia['latency_ms_median'] + im['latency_ms_median']:.1f} ms "
          f"(target < 50 ms).",
          f"- demo_session: {len(ses)} rows, {ses.t_s.max():.0f} s, composited from the two replays."]
    (C.TABLE_DIR / "final_numbers_demo.md").write_text("\n".join(md))
    json.dump(dict(attention=ia, attention_upper_quartile=iu, movement=im), open(OUT / "demo_sources.json", "w"), indent=1)
    print("\n".join(md))
    if a.live:
        live(ses)


if __name__ == "__main__":
    main()
