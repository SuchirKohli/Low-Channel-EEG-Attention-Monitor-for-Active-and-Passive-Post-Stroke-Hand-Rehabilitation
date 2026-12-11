"""Final 04b - what if Brandl were the TRAINING set?

(1) Brandl leave-one-subject-out: train the core attention model on 15
    participants (clean = focused vs news/flicker/stimulation = distracted),
    test on the held-out one (zero-shot, and Platt-calibrated on its first
    half of blocks; test = second half, same split as final_04).
(2) Reverse transfer: train on all of Brandl, test on EEGMAT's held-out
    halves (same test windows as final_02).
Compared with the EEGMAT-trained model (final_02 / final_04).

Output: results/tables/final_brandl_training.csv, appended to
final_numbers_brandl.md.
Run: ./run.sh scripts/final_04b_brandl_training.py
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from neurorehab import config as C                 # noqa: E402
from neurorehab import engagement as EN            # noqa: E402
from neurorehab import evaluation as E             # noqa: E402
import final_02_attention_eegmat as A               # noqa: E402
import final_04_brandl_external as B                # noqa: E402

MAIN = B.MAIN
data = [joblib.load(f) for f in sorted(B.CACHE.glob("pp*.joblib"),
                                       key=lambda p: int(p.stem[2:]))]


def brandl_sets(d, dist_list):
    """Normalised core features, labels, calibration/test masks."""
    core = [d["names"].index(n) for n in EN.CORE_NAMES]
    Z = EN.Baseline().fit(d["fbase"][:, core])(d["feat"][:, core])
    meta = d["meta"].copy()
    meta["task"] = np.where(meta.task.isin(dist_list), "dist", meta.task)
    cal, te, y = B.split(meta, "dist")
    return Z, y, cal, te


rows = []
# (1) Brandl LOSO, per distractor and pooled
for target in MAIN + ["pooled"]:
    dl = MAIN if target == "pooled" else [target]
    S = [brandl_sets(d, dl) for d in data]
    for i, d in enumerate(data):
        others = [j for j in range(len(data)) if j != i]
        Zp = np.concatenate([S[j][0][S[j][2] | S[j][3]] for j in others])
        yp = np.concatenate([S[j][1][S[j][2] | S[j][3]] for j in others])
        gp = np.concatenate([np.full((S[j][2] | S[j][3]).sum(), j) for j in others])
        m = EN.AttentionScore(n_boot=20, seed=C.RANDOM_STATE + i).pretrain(Zp, yp, gp)
        Z, y, cal, te = S[i]
        r = dict(pp=d["pp"], distractor=target, train="Brandl LOSO",
                 auc_zero_shot=E.auc(y[te], m.predict(Z[te])["score"]))
        mc = copy.deepcopy(m).calibrate(Z[cal], y[cal])
        r["auc_calibrated"] = E.auc(y[te], mc.predict(Z[te])["score"])
        rows.append(r)
res = pd.DataFrame(rows)

# (2) train on all Brandl (pooled main distractors) -> test on EEGMAT
S = [brandl_sets(d, MAIN) for d in data]
Zb = np.concatenate([s[0][s[2] | s[3]] for s in S])
yb = np.concatenate([s[1][s[2] | s[3]] for s in S])
gb = np.concatenate([np.full((s[2] | s[3]).sum(), j) for j, s in enumerate(S)])
mb = EN.AttentionScore(n_boot=20).pretrain(Zb, yb, gb)
rev = []
for k in range(36):
    dd = A.subject_data(k)
    _, _, _, Zte, yte, _ = A.normalised(dd, "feat", A.cols(dd["names"], "core"))
    rev.append(dict(subject=k, auc=E.auc(yte, mb.predict(Zte)["score"])))
rev = pd.DataFrame(rev)

res.to_csv(C.TABLE_DIR / "final_brandl_training.csv", index=False)
rev.to_csv(C.TABLE_DIR / "final_brandl_to_eegmat.csv", index=False)
ext = pd.read_csv(C.TABLE_DIR / "final_brandl_results.csv")
md = ["", "## What if Brandl were the training set? (final_04b)", "",
      "| distractor | EEGMAT-trained zero-shot | Brandl-trained zero-shot (LOSO) | EEGMAT-trained calibrated | Brandl-trained calibrated | subject-only (Brandl, own data) |",
      "|---|---|---|---|---|---|"]
for t in MAIN + ["pooled"]:
    g = res[res.distractor == t]
    e = ext[ext.distractor == t] if t != "pooled" else ext[ext.distractor.isin(MAIN)]
    _, p = E.sign_flip_test(g.auc_zero_shot)
    md.append(f"| {t} | {e.auc_zero_shot.median():.3f} | {g.auc_zero_shot.median():.3f} (p={p:.2g}) "
              f"| {e.auc_calibrated.median():.3f} | {g.auc_calibrated.median():.3f} "
              f"| {e.auc_subject_only.median():.3f} |")
md.append(f"\nReverse transfer, Brandl-trained → EEGMAT held-out halves: median AUC "
          f"{rev.auc.median():.3f} (EEGMAT-trained zero-shot on the same windows: 0.719).")
f = C.TABLE_DIR / "final_numbers_brandl.md"
f.write_text(f.read_text().split("\n## What if Brandl")[0] + "\n".join(md) + "\n")
print("\n".join(md))
