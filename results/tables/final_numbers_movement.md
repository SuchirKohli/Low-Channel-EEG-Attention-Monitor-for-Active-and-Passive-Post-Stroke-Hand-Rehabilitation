# Movement indicator on EEGMMIDB (final_03)

N = 105 subjects; leave-one-run-out (3 runs).

## Detector replay (target8, causal filter, 2 s window, 4 Hz updates)

- Window AUC: median 0.804 (IQR 0.722–0.887)
- Balanced accuracy: median 0.712
- False-positive rate during rest: median 32.4%
- With 1-s display smoothing: AUC 0.814, balanced accuracy 0.727, false positives at rest 30.4%
- Movements detected within the movement + 1 s: 98.8%; detection latency after cue: median 0.70 s (IQR 0.15–1.50)
- EMG-proxy null (45–57 Hz, peripheral, epochs): median AUC 0.595

## Channel ladder (per-channel θ/mu/β power, leave-one-run-out AUC)

| set | n ch | median AUC | random sets same size: median (IQR) | above random |
|---|---|---|---|---|
| full | 64 | 0.836 | – | – |
| sixteen | 16 | 0.816 | 0.798 (0.719–0.874) | yes |
| target8 | 8 | 0.812 | 0.767 (0.684–0.852) | yes |
| core5 | 5 | 0.791 | 0.739 (0.665–0.840) | yes |
| four | 4 | 0.788 | 0.731 (0.663–0.824) | yes |
| two | 2 | 0.739 | 0.692 (0.630–0.780) | yes |

Full 0.836; target8 0.812; criterion (within 0.05): met.