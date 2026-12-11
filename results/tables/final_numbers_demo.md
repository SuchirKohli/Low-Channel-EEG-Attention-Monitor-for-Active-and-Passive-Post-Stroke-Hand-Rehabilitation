# Demo streams (final_05)

- Attention replay: EEGMAT Subject09 (held-out AUC closest to the group median 0.736); AUC on this online replay's test part 0.735.
- Upper-quartile example (illustration only): EEGMAT Subject04, replay test AUC 0.879 -> attention_eegmat_S04_upper_quartile, demo_session_upper_quartile.
- Movement replay: EEGMMIDB S016 run 3 (AUC 0.804; group median 0.804).
- Update compute time, attention (5 ch features + 50-model ensemble): median 2.1 ms, p95 3.8 ms.
- Update compute time, movement (8 ch): median 2.56 ms, p95 5.94 ms.
- Total per 0.25 s update: ≈ 4.6 ms (target < 50 ms).
- demo_session: 720 rows, 180 s, composited from the two replays.