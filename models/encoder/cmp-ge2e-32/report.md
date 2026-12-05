# Few-shot evaluation: cmp-ge2e-32

Checkpoint `best` (step 4800), 61,920 weights (~60 KB as int8), 4.03M multiply-adds per clip, 32-d embedding, features logmel-v1. Generated 2026-12-04T04:53:57.212Z.

All words and speakers below were **never seen in training**. *Accept* = recognised as the right word, *subst* = recognised as the wrong word, *reject* = returned unknown, at the threshold where 5% (or 1%) of unknown-word queries are wrongly accepted. Invented-name rows are **synthetic** (Kokoro voices).

Quick comparison run (--clean-only): no int8, noisy-query or confusable-name sections.

## Trained encoder (cmp-ge2e-32)

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 1-shot | 90.3% | 19.9% | 59.5% | 2.2% | 38.3% | 27.3% | 30248 + 32927 unknown |
| SC · same-speaker 3-shot | 95.7% | 12.8% | 77.5% | 1.1% | 21.4% | 56.0% | 7879 + 16658 unknown |
| SC · same-speaker 5-shot | 96.0% | 11.4% | 83.6% | 0.7% | 15.6% | 68.6% | 697 + 2208 unknown |
| SC · cross-speaker 10-way 1-shot | 62.8% | 46.7% | 19.6% | 4.1% | 76.3% | 7.0% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 3-shot | 71.4% | 39.8% | 25.9% | 3.7% | 70.4% | 10.6% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 5-shot | 72.3% | 39.1% | 27.1% | 3.4% | 69.5% | 11.8% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 10-shot | 64.6% | 46.4% | 17.4% | 4.0% | 78.7% | 6.7% | 20000 + 20000 unknown |
| MSWC test · multi-spk 10-way 1-shot | 76.0% | 34.5% | 31.5% | 3.5% | 65.0% | 12.8% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 3-shot | 87.3% | 23.0% | 50.4% | 2.6% | 47.0% | 24.0% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 90.3% | 19.8% | 57.5% | 2.3% | 40.3% | 28.0% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 10-shot | 92.0% | 17.9% | 60.9% | 1.9% | 37.2% | 32.2% | 20000 + 40000 unknown |
| Invented names (synthetic) · same-voice 10-way 5-shot | 99.4% | 3.0% | 97.6% | 0.4% | 2.0% | 93.4% | 4800 + 4320 unknown |
| Invented names (synthetic) · cross-voice 10-way 5-shot | 79.1% | 33.9% | 34.1% | 3.0% | 63.0% | 16.6% | 10000 + 9000 unknown |
| MSWC test · multi-spk 20-way 5-shot | 84.7% | 26.2% | 45.4% | 2.9% | 51.8% | 20.6% | 10000 + 10000 unknown |
| MSWC test · multi-spk 50-way 5-shot | 73.6% | 35.9% | 29.1% | 3.5% | 67.4% | 10.9% | 25000 + 10000 unknown |
| MSWC test · multi-spk 100-way 5-shot | 64.1% | 44.6% | 19.8% | 3.8% | 76.4% | 6.5% | 50000 + 10000 unknown |

## Deployable operating point (threshold fixed on dev data)

One threshold per margin setting, calibrated for 5% FAR on the **dev** tasks, then applied unchanged to every test task. This is what a device would actually experience; the FAR column shows how well the dev calibration transfers.

| Task | margin 0 (τ=0.765): FAR / accept / subst | margin 0.03 (τ=0.759): FAR / accept / subst | margin 0.06 (τ=0.755): FAR / accept / subst | margin 0.1 (τ=0.746): FAR / accept / subst |
|---|---|---|---|---|
| SC · same-speaker 1-shot | 14.3% / 76.2% / 4.3% | 13.5% / 75.5% / 3.0% | 12.3% / 73.9% / 2.0% | 11.0% / 70.6% / 1.2% |
| SC · same-speaker 3-shot | 16.3% / 89.2% / 2.0% | 15.8% / 88.5% / 1.2% | 14.4% / 86.6% / 0.7% | 12.5% / 82.7% / 0.3% |
| SC · same-speaker 5-shot | 13.5% / 89.4% / 2.0% | 12.8% / 87.9% / 0.9% | 11.7% / 84.6% / 0.3% | 11.0% / 79.8% / 0.0% |
| SC · cross-speaker 10-way 1-shot | 5.1% / 20.0% / 4.2% | 5.5% / 20.9% / 4.2% | 5.5% / 21.0% / 3.9% | 5.6% / 21.1% / 3.4% |
| SC · cross-speaker 10-way 3-shot | 6.0% / 28.2% / 4.3% | 6.4% / 29.0% / 4.1% | 6.3% / 28.9% / 3.6% | 6.3% / 28.5% / 2.9% |
| SC · cross-speaker 10-way 5-shot | 6.0% / 29.8% / 4.0% | 6.4% / 30.5% / 3.7% | 6.3% / 30.4% / 3.3% | 6.3% / 29.7% / 2.7% |
| SC · cross-speaker 10-way 10-shot | 6.2% / 19.7% / 4.9% | 6.6% / 20.5% / 4.7% | 6.6% / 20.5% / 4.2% | 6.4% / 20.0% / 3.4% |
| MSWC test · multi-spk 10-way 1-shot | 1.4% / 15.4% / 1.0% | 1.5% / 16.3% / 1.1% | 1.6% / 17.1% / 1.0% | 1.8% / 18.3% / 1.0% |
| MSWC test · multi-spk 10-way 3-shot | 2.0% / 34.3% / 1.3% | 2.2% / 35.9% / 1.1% | 2.3% / 36.5% / 1.0% | 2.5% / 38.2% / 0.9% |
| MSWC test · multi-spk 10-way 5-shot | 2.1% / 41.5% / 1.2% | 2.3% / 43.1% / 1.1% | 2.4% / 44.1% / 0.9% | 2.7% / 45.5% / 0.7% |
| MSWC test · multi-spk 10-way 10-shot | 2.6% / 49.0% / 1.3% | 2.8% / 50.5% / 1.1% | 2.9% / 51.1% / 0.8% | 3.2% / 52.3% / 0.6% |
| MSWC test · multi-spk 20-way 5-shot | 3.9% / 41.2% / 2.5% | 4.2% / 42.3% / 2.1% | 4.3% / 42.6% / 1.6% | 4.5% / 43.3% / 1.2% |
| MSWC test · multi-spk 50-way 5-shot | 9.3% / 40.5% / 6.1% | 9.3% / 40.8% / 5.0% | 8.7% / 39.6% / 3.8% | 8.0% / 37.3% / 2.6% |
| MSWC test · multi-spk 100-way 5-shot | 17.2% / 39.0% / 11.1% | 15.8% / 37.8% / 8.7% | 13.0% / 34.8% / 5.9% | 9.7% / 29.7% / 3.3% |
