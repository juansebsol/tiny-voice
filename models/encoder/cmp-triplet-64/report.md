# Few-shot evaluation: cmp-triplet-64

Checkpoint `best` (step 4800), 66,048 weights (~65 KB as int8), 4.04M multiply-adds per clip, 64-d embedding, features logmel-v1. Generated 2026-12-04T16:24:02.482Z.

All words and speakers below were **never seen in training**. *Accept* = recognised as the right word, *subst* = recognised as the wrong word, *reject* = returned unknown, at the threshold where 5% (or 1%) of unknown-word queries are wrongly accepted. Invented-name rows are **synthetic** (Kokoro voices).

Quick comparison run (--clean-only): no int8, noisy-query or confusable-name sections.

## Trained encoder (cmp-triplet-64)

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 1-shot | 88.4% | 22.7% | 51.8% | 2.2% | 46.0% | 23.0% | 30248 + 32927 unknown |
| SC · same-speaker 3-shot | 94.7% | 15.2% | 71.4% | 1.3% | 27.4% | 47.6% | 7879 + 16658 unknown |
| SC · same-speaker 5-shot | 96.0% | 13.8% | 76.2% | 1.4% | 22.4% | 55.4% | 697 + 2208 unknown |
| SC · cross-speaker 10-way 1-shot | 59.5% | 49.5% | 15.2% | 4.2% | 80.7% | 4.7% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 3-shot | 68.0% | 42.9% | 20.9% | 4.0% | 75.1% | 7.6% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 5-shot | 68.8% | 42.4% | 21.1% | 3.7% | 75.2% | 7.5% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 10-shot | 61.2% | 50.3% | 13.3% | 4.0% | 82.7% | 4.4% | 20000 + 20000 unknown |
| MSWC test · multi-spk 10-way 1-shot | 72.7% | 37.5% | 26.1% | 3.8% | 70.0% | 9.6% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 3-shot | 84.2% | 26.9% | 41.7% | 2.8% | 55.4% | 17.4% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 87.3% | 23.8% | 47.8% | 2.5% | 49.6% | 22.2% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 10-shot | 89.0% | 22.2% | 51.2% | 2.4% | 46.4% | 23.9% | 20000 + 40000 unknown |
| Invented names (synthetic) · same-voice 10-way 5-shot | 99.1% | 5.6% | 93.9% | 0.5% | 5.5% | 81.0% | 4800 + 4320 unknown |
| Invented names (synthetic) · cross-voice 10-way 5-shot | 74.8% | 37.8% | 27.7% | 3.6% | 68.8% | 10.7% | 10000 + 9000 unknown |
| MSWC test · multi-spk 20-way 5-shot | 80.1% | 31.2% | 36.1% | 3.1% | 60.8% | 13.5% | 10000 + 10000 unknown |
| MSWC test · multi-spk 50-way 5-shot | 67.2% | 42.5% | 21.8% | 4.0% | 74.2% | 7.4% | 25000 + 10000 unknown |
| MSWC test · multi-spk 100-way 5-shot | 56.6% | 51.4% | 13.8% | 4.1% | 82.1% | 3.8% | 50000 + 10000 unknown |

## Deployable operating point (threshold fixed on dev data)

One threshold per margin setting, calibrated for 5% FAR on the **dev** tasks, then applied unchanged to every test task. This is what a device would actually experience; the FAR column shows how well the dev calibration transfers.

| Task | margin 0 (τ=0.824): FAR / accept / subst | margin 0.03 (τ=0.821): FAR / accept / subst | margin 0.06 (τ=0.816): FAR / accept / subst | margin 0.1 (τ=0.808): FAR / accept / subst |
|---|---|---|---|---|
| SC · same-speaker 1-shot | 13.0% / 69.0% / 4.4% | 11.7% / 67.7% / 2.9% | 10.8% / 65.8% / 2.0% | 9.5% / 62.0% / 1.2% |
| SC · same-speaker 3-shot | 14.5% / 84.2% / 2.2% | 13.5% / 82.5% / 1.1% | 12.5% / 80.4% / 0.7% | 10.8% / 75.5% / 0.3% |
| SC · same-speaker 5-shot | 11.7% / 85.1% / 1.7% | 11.1% / 83.5% / 0.9% | 10.3% / 80.5% / 0.3% | 9.1% / 73.7% / 0.1% |
| SC · cross-speaker 10-way 1-shot | 5.4% / 15.9% / 4.4% | 5.3% / 16.0% / 4.0% | 5.5% / 16.2% / 3.8% | 5.4% / 16.4% / 3.4% |
| SC · cross-speaker 10-way 3-shot | 5.9% / 23.0% / 4.5% | 6.0% / 23.0% / 4.0% | 6.1% / 23.2% / 3.6% | 5.9% / 23.0% / 2.9% |
| SC · cross-speaker 10-way 5-shot | 6.5% / 24.2% / 4.7% | 6.4% / 24.0% / 4.1% | 6.6% / 24.0% / 3.5% | 6.4% / 23.5% / 2.7% |
| SC · cross-speaker 10-way 10-shot | 6.4% / 15.5% / 5.1% | 6.3% / 15.3% / 4.7% | 6.4% / 15.7% / 4.2% | 6.0% / 15.1% / 3.6% |
| MSWC test · multi-spk 10-way 1-shot | 1.7% / 13.6% / 1.5% | 1.8% / 13.9% / 1.4% | 1.9% / 14.8% / 1.4% | 2.1% / 15.8% / 1.3% |
| MSWC test · multi-spk 10-way 3-shot | 2.4% / 28.2% / 1.4% | 2.4% / 28.8% / 1.2% | 2.5% / 30.0% / 1.1% | 2.7% / 31.1% / 0.8% |
| MSWC test · multi-spk 10-way 5-shot | 2.5% / 34.3% / 1.4% | 2.5% / 34.8% / 1.2% | 2.7% / 36.3% / 0.9% | 2.9% / 37.3% / 0.8% |
| MSWC test · multi-spk 10-way 10-shot | 2.9% / 40.5% / 1.6% | 2.9% / 40.9% / 1.2% | 3.1% / 42.0% / 1.0% | 3.3% / 42.7% / 0.7% |
| MSWC test · multi-spk 20-way 5-shot | 4.4% / 33.8% / 2.8% | 4.3% / 33.8% / 2.3% | 4.5% / 34.5% / 1.9% | 4.6% / 34.1% / 1.5% |
| MSWC test · multi-spk 50-way 5-shot | 10.2% / 32.8% / 7.4% | 9.5% / 31.8% / 5.8% | 9.3% / 30.8% / 4.4% | 7.8% / 27.7% / 2.7% |
| MSWC test · multi-spk 100-way 5-shot | 18.8% / 31.4% / 13.4% | 15.9% / 28.9% / 9.5% | 13.0% / 26.3% / 6.5% | 8.7% / 20.7% / 3.4% |
