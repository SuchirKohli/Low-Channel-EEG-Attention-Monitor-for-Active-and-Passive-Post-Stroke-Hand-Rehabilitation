# Data (not included)

The scripts expect the three public datasets in this folder:

```
data/
  eegmat/eeg-during-mental-arithmetic-tasks-1.0.0/   Subject00_1.edf … Subject35_2.edf, subject-info.csv
  eegmmidb/                                          S001R01.edf … (any sub-folder layout; found by search)
  brandl/                                            pp1.mat … pp16.mat, mnt.mat
```

You can put the data elsewhere by setting `NEUROREHAB_ROOT` to a folder that contains `data/` and `results/`.

## 1. EEGMAT: EEG during mental arithmetic (Zyma et al., 2019)
<https://physionet.org/content/eegmat/1.0.0/>

```bash
wget -r -N -c -np -nH --cut-dirs=3 -P data/eegmat/eeg-during-mental-arithmetic-tasks-1.0.0 \
     https://physionet.org/files/eegmat/1.0.0/
```

## 2. EEG Motor Movement/Imagery (EEGMMIDB; Schalk et al., 2004)
<https://physionet.org/content/eegmmidb/1.0.0/>

Only runs 1, 3, 7 and 11 are used. The easiest way to get them is MNE's downloader:

```python
import mne
for s in range(1, 110):
    mne.datasets.eegbci.load_data(s, [1, 3, 7, 11], path="data/eegmmidb", update_path=False)
```

S088, S092 and S100 (recorded at 128 Hz) and S104 are excluded automatically, which leaves N = 105.

## 3. Motor imagery under distraction (Brandl & Blankertz, 2020)
<https://doi.org/10.14279/depositonce-9827.2> (TU Berlin DepositOnce; licence CC BY-NC-ND 4.0)

Download `pp1.mat` … `pp16.mat` and `mnt.mat` into `data/brandl/`. `brandl_urls.txt` lists the file identifiers for each participant on the repository page.

The licence does not allow redistributing modified data, so the derived caches in `results/cache/` are not part of this repository.

## Citations
- I. Zyma *et al.*, "Electroencephalograms during mental arithmetic task performance," *Data*, vol. 4, no. 1, p. 14, 2019.
- G. Schalk *et al.*, "BCI2000: A general-purpose brain-computer interface (BCI) system," *IEEE Trans. Biomed. Eng.*, vol. 51, no. 6, pp. 1034–1043, 2004.
- A. L. Goldberger *et al.*, "PhysioBank, PhysioToolkit, and PhysioNet," *Circulation*, vol. 101, no. 23, pp. e215–e220, 2000.
- S. Brandl and B. Blankertz, "Motor imagery under distraction—An open access BCI dataset," *Front. Neurosci.*, vol. 14, 566147, 2020.
