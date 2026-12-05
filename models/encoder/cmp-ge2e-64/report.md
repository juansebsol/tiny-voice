# Few-shot evaluation: cmp-ge2e-64

Checkpoint `best` (step 4800), 66,048 weights (~65 KB as int8), 4.04M multiply-adds per clip, 64-d embedding, features logmel-v1. Generated 2026-12-04T05:14:00.749Z.

All words and speakers below were **never seen in training**. *Accept* = recognised as the right word, *subst* = recognised as the wrong word, *reject* = returned unknown, at the threshold where 5% (or 1%) of unknown-word queries are wrongly accepted. Invented-name rows are **synthetic** (Kokoro voices).

Quick comparison run (--clean-only): no int8, noisy-query or confusable-name sections.

## Trained encoder (cmp-ge2e-64)

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 1-shot | 90.5% | 19.9% | 59.7% | 1.9% | 38.3% | 31.3% | 30248 + 32927 unknown |
| SC · same-speaker 3-shot | 96.0% | 12.9% | 77.6% | 1.0% | 21.4% | 55.2% | 7879 + 16658 unknown |
| SC · same-speaker 5-shot | 96.3% | 10.5% | 81.8% | 0.9% | 17.4% | 71.0% | 697 + 2208 unknown |
| SC · cross-speaker 10-way 1-shot | 62.9% | 46.8% | 19.3% | 3.8% | 76.9% | 7.1% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 3-shot | 71.9% | 39.2% | 26.3% | 3.6% | 70.1% | 10.4% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 5-shot | 72.1% | 39.3% | 27.4% | 3.4% | 69.2% | 11.7% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 10-shot | 66.5% | 44.7% | 18.5% | 3.9% | 77.7% | 7.1% | 20000 + 20000 unknown |
| MSWC test · multi-spk 10-way 1-shot | 76.1% | 34.3% | 32.0% | 3.4% | 64.7% | 13.0% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 3-shot | 88.0% | 22.5% | 51.3% | 2.6% | 46.1% | 22.9% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 90.6% | 19.5% | 58.4% | 2.2% | 39.5% | 28.4% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 10-shot | 92.3% | 17.7% | 62.0% | 1.9% | 36.1% | 32.5% | 20000 + 40000 unknown |
| Invented names (synthetic) · same-voice 10-way 5-shot | 99.4% | 3.5% | 97.5% | 0.5% | 2.0% | 90.1% | 4800 + 4320 unknown |
| Invented names (synthetic) · cross-voice 10-way 5-shot | 79.9% | 33.1% | 35.0% | 3.2% | 61.8% | 16.4% | 10000 + 9000 unknown |
| MSWC test · multi-spk 20-way 5-shot | 85.3% | 25.0% | 46.5% | 2.9% | 50.6% | 19.7% | 10000 + 10000 unknown |
| MSWC test · multi-spk 50-way 5-shot | 74.6% | 35.4% | 29.8% | 3.3% | 67.0% | 11.9% | 25000 + 10000 unknown |
| MSWC test · multi-spk 100-way 5-shot | 65.2% | 43.9% | 19.8% | 3.8% | 76.5% | 5.7% | 50000 + 10000 unknown |

## Deployable operating point (threshold fixed on dev data)

One threshold per margin setting, calibrated for 5% FAR on the **dev** tasks, then applied unchanged to every test task. This is what a device would actually experience; the FAR column shows how well the dev calibration transfers.

| Task | margin 0 (τ=0.751): FAR / accept / subst | margin 0.03 (τ=0.747): FAR / accept / subst | margin 0.06 (τ=0.742): FAR / accept / subst | margin 0.1 (τ=0.731): FAR / accept / subst |
|---|---|---|---|---|
| SC · same-speaker 1-shot | 14.4% / 76.0% / 3.9% | 13.4% / 75.3% / 2.7% | 12.3% / 73.8% / 1.9% | 11.2% / 71.0% / 1.2% |
| SC · same-speaker 3-shot | 16.6% / 89.5% / 1.8% | 15.7% / 88.9% / 1.0% | 14.6% / 87.2% / 0.5% | 13.2% / 83.9% / 0.3% |
| SC · same-speaker 5-shot | 12.6% / 91.0% / 2.0% | 11.7% / 90.0% / 1.1% | 10.7% / 88.1% / 0.6% | 9.9% / 82.2% / 0.4% |
| SC · cross-speaker 10-way 1-shot | 5.1% / 19.4% / 3.8% | 5.2% / 19.6% / 3.7% | 5.3% / 19.9% / 3.4% | 5.5% / 20.6% / 3.2% |
| SC · cross-speaker 10-way 3-shot | 6.0% / 28.4% / 4.1% | 6.1% / 28.8% / 3.6% | 6.2% / 28.9% / 3.2% | 6.5% / 29.3% / 2.8% |
| SC · cross-speaker 10-way 5-shot | 6.0% / 29.6% / 4.0% | 6.1% / 29.8% / 3.6% | 6.4% / 30.0% / 3.2% | 6.6% / 30.2% / 2.7% |
| SC · cross-speaker 10-way 10-shot | 5.7% / 20.0% / 4.4% | 5.9% / 20.3% / 4.2% | 5.8% / 20.5% / 3.9% | 6.0% / 20.9% / 3.3% |
| MSWC test · multi-spk 10-way 1-shot | 1.4% / 15.9% / 1.1% | 1.4% / 16.5% / 1.1% | 1.6% / 17.4% / 1.1% | 1.8% / 19.1% / 1.0% |
| MSWC test · multi-spk 10-way 3-shot | 2.1% / 34.6% / 1.2% | 2.2% / 35.5% / 1.1% | 2.3% / 36.7% / 1.0% | 2.6% / 38.9% / 0.8% |
| MSWC test · multi-spk 10-way 5-shot | 2.2% / 42.7% / 1.1% | 2.4% / 43.5% / 0.9% | 2.5% / 44.5% / 0.8% | 2.9% / 46.6% / 0.6% |
| MSWC test · multi-spk 10-way 10-shot | 2.7% / 50.3% / 1.3% | 2.8% / 51.2% / 1.0% | 3.0% / 52.0% / 0.8% | 3.3% / 54.0% / 0.6% |
| MSWC test · multi-spk 20-way 5-shot | 4.0% / 42.4% / 2.4% | 4.2% / 43.0% / 2.0% | 4.3% / 43.3% / 1.6% | 4.6% / 43.8% / 1.1% |
| MSWC test · multi-spk 50-way 5-shot | 9.7% / 41.3% / 6.0% | 9.4% / 41.1% / 4.8% | 8.9% / 40.4% / 3.6% | 8.3% / 38.3% / 2.4% |
| MSWC test · multi-spk 100-way 5-shot | 17.8% / 39.6% / 11.3% | 15.7% / 38.0% / 8.4% | 13.2% / 35.5% / 5.8% | 10.3% / 31.3% / 3.3% |
