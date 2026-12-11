"""Final 01 - dataset audit. Reads every file once and records the facts the
README relies on (sampling rates, channels, durations, exclusions, group
balance). Output: results/tables/final_dataset_audit.csv and
results/tables/final_eegmat_groups.csv.

Run: ./run.sh scripts/final_01_dataset_audit.py
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import mne
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurorehab import config as C          # noqa: E402

mne.set_log_level("ERROR")
TARGET8 = C.MONTAGES["target8"]


def audit_eegmat():
    rows = []
    for k in range(36):
        for part in (1, 2):
            f = C.EEGMAT_DIR / f"Subject{k:02d}_{part}.edf"
            r = mne.io.read_raw_edf(f, preload=False)
            rows.append(dict(dataset="EEGMAT", subject=f"Subject{k:02d}",
                             file=f.name, kind="rest" if part == 1 else "task",
                             sfreq=r.info["sfreq"], n_channels=len(r.ch_names),
                             duration_s=round(r.n_times / r.info["sfreq"], 1)))
    return rows


def audit_eegmmidb():
    rows = []
    for f in sorted(glob.glob(str(C.EEGMMIDB_DIR / "**" / "S*R*.edf"), recursive=True)):
        r = mne.io.read_raw_edf(f, preload=False)
        rows.append(dict(dataset="EEGMMIDB", subject=Path(f).name[:4],
                         file=Path(f).name, kind=f"R{Path(f).name[5:7]}",
                         sfreq=r.info["sfreq"], n_channels=len(r.ch_names),
                         duration_s=round(r.n_times / r.info["sfreq"], 1)))
    return rows


def audit_brandl():
    rows = []
    from neurorehab.brandl import load_brandl
    for pp in range(1, 17):
        if not (C.BRANDL_DIR / f"pp{pp}.mat").exists():
            continue
        raw, ev = load_brandl(pp, "feedback")
        missing = [c for c in TARGET8 if c not in raw.ch_names]
        rows.append(dict(dataset="Brandl", subject=f"pp{pp}", file=f"pp{pp}.mat",
                         kind="feedback", sfreq=raw.info["sfreq"],
                         n_channels=len(raw.ch_names),
                         duration_s=round(raw.times[-1], 1),
                         n_trials=len(ev), n_blocks=int(ev.block.nunique()),
                         target8_missing=";".join(missing)))
    return rows


def eegmat_groups():
    info = pd.read_csv(C.EEGMAT_DIR / "subject-info.csv")
    g = info["Count quality"]
    out = dict(
        n_good=int((g == 1).sum()), n_poor=int((g == 0).sum()),
        age_median_good=info.Age[g == 1].median(),
        age_median_poor=info.Age[g == 0].median(),
        p_age=stats.mannwhitneyu(info.Age[g == 1], info.Age[g == 0]).pvalue,
        p_gender=stats.fisher_exact(pd.crosstab(info.Gender, g).to_numpy())[1],
        p_year=stats.chi2_contingency(pd.crosstab(info["Recording year"], g))[1],
        year_table=pd.crosstab(info["Recording year"], g).to_dict(),
    )
    return out


def main():
    rows = audit_eegmat() + audit_eegmmidb() + audit_brandl()
    df = pd.DataFrame(rows)
    df.to_csv(C.TABLE_DIR / "final_dataset_audit.csv", index=False)
    g = eegmat_groups()
    pd.DataFrame([g]).to_csv(C.TABLE_DIR / "final_eegmat_groups.csv", index=False)

    print("EEGMAT durations (s):")
    print(df[df.dataset == "EEGMAT"].groupby("kind").duration_s.describe())
    mm = df[df.dataset == "EEGMMIDB"]
    print("EEGMMIDB subjects:", mm.subject.nunique(),
          "| non-160 Hz:", sorted(mm[mm.sfreq != 160].subject.unique()))
    print("Brandl:", df[df.dataset == "Brandl"][
        ["subject", "sfreq", "n_channels", "n_trials", "n_blocks",
         "target8_missing"]].to_string(index=False))
    print("EEGMAT groups:", g)


if __name__ == "__main__":
    main()
