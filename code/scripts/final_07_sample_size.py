"""Final 07 - how many participants does our own study need?
Uses the per-participant held-out AUCs from EEGMAT (final_02) as the best
available estimate of how individuals respond. For N participants it gives
  (a) P(success criterion: >= 75% of participants reach AUC >= 0.70)
      exactly from the binomial with p = observed fraction >= 0.70, and
  (b) power of the group test (sign-flip on AUC - 0.5, alpha 0.05) by
      resampling N participants' AUCs 2000 times.
Output: results/tables/final_sample_size.csv / final_numbers_sample_size.md
Run: ./run.sh scripts/final_07_sample_size.py
"""
import sys
from math import ceil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurorehab import config as C          # noqa: E402
from neurorehab import evaluation as E      # noqa: E402

res = pd.read_csv(C.TABLE_DIR / "final_attn_within.csv")
res = res[res.tag.isna() & (res.features == "core") & (res.frac == 0.48)]
rng = np.random.default_rng(C.RANDOM_STATE)
rows = []
for mode in ("calibrated", "subject_only"):
    auc = res[res["mode"] == mode].auc.to_numpy()
    p = (auc >= 0.70).mean()
    for n in (4, 6, 8, 10, 12):
        k = ceil(0.75 * n)
        p_crit = 1 - binom.cdf(k - 1, n, p)
        sig = []
        for _ in range(2000):
            s = rng.choice(auc, n, replace=True)
            sig.append(E.sign_flip_test(s, n_perm=999, seed=int(rng.integers(1e9)))[1] < 0.05)
        rows.append(dict(model=mode, n=n, p_ge_070=p, need=k,
                         p_meet_criterion=p_crit, power_group_test=np.mean(sig)))
df = pd.DataFrame(rows)
df.to_csv(C.TABLE_DIR / "final_sample_size.csv", index=False)
md = ["# Sample size for our own study (final_07)", "",
      "| model | N | criterion (≥75% reach AUC ≥ 0.70) | P(meet criterion) | power, group test |",
      "|---|---|---|---|---|"]
for r in df.itertuples():
    md.append(f"| {r.model} | {r.n} | ≥ {r.need}/{r.n} | {r.p_meet_criterion:.2f} | {r.power_group_test:.2f} |")
(C.TABLE_DIR / "final_numbers_sample_size.md").write_text("\n".join(md))
print("\n".join(md))
