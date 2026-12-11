"""Final 02b - is the PDC gain on EEGMAT attention or recording-level change?
Uses the final_02 caches. Compares, subject-only (48% calibration):
  core vs core+PDC on (i) rest vs task (different recordings) and
  (ii) early rest vs late rest (same recording, no task change).
A feature that mostly tracks recording/drift should gain on (i) AND (ii).
Output: results/tables/final_attn_pdc_check.csv (+ md appended to the
attention numbers)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from neurorehab import config as C            # noqa: E402
from neurorehab import engagement as EN       # noqa: E402
from neurorehab import evaluation as E        # noqa: E402
import final_02_attention_eegmat as A          # noqa: E402

rows = []
for k in range(36):
    d = A.subject_data(k)
    if not d["has_drift"]:
        continue
    names = d["names"]
    for fs in ("core", "pdc"):
        ix = A.cols(names, fs)
        r = dict(subject=k, features=fs)
        for comp, args in (("rest_vs_task", ("rest_late", "task", "base")),
                           ("early_vs_late_rest", ("rest_early", "rest_late", "base_drift"))):
            Ztr, ytr, ttr, Zte, yte, _ = A.normalised(d, "feat", ix, *args)
            cm = A.calib_mask(ttr, 0.48)
            m = EN.AttentionScore(n_boot=5).fit_subject(Ztr[cm], ytr[cm])
            r[comp] = E.auc(yte, m.predict(Zte)["score"])
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(C.TABLE_DIR / "final_attn_pdc_check.csv", index=False)
w = df.pivot(index="subject", columns="features")
md = ["", "## PDC check: attention or recording change? (subject-only, 48%)", "",
      "| comparison | core | core+PDC | ΔAUC median | p (Wilcoxon) |", "|---|---|---|---|---|"]
for comp in ("rest_vs_task", "early_vs_late_rest"):
    a, b = w[comp]["core"], w[comp]["pdc"]
    md.append(f"| {comp} | {a.median():.3f} | {b.median():.3f} | {(b - a).median():+.3f} | "
              f"{stats.wilcoxon(b, a).pvalue:.2g} |")
txt = "\n".join(md)
f = C.TABLE_DIR / "final_numbers_attention.md"
f.write_text(f.read_text().split("\n## PDC check")[0] + txt + "\n")
print(txt)
