# Few-shot evaluation: cmp-softmax-64

Checkpoint `best` (step 4800), 66,048 weights (~65 KB as int8), 4.04M multiply-adds per clip, 64-d embedding, features logmel-v1. Generated 2026-12-04T16:24:21.697Z.

All words and speakers below were **never seen in training**. *Accept* = recognised as the right word, *subst* = recognised as the wrong word, *reject* = returned unknown, at the threshold where 5% (or 1%) of unknown-word queries are wrongly accepted. Invented-name rows are **synthetic** (Kokoro voices).

Quick comparison run (--clean-only): no int8, noisy-query or confusable-name sections.

## Trained encoder (cmp-softmax-64)

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 1-shot | 89.9% | 20.4% | 59.5% | 2.0% | 38.5% | 33.6% | 30248 + 32927 unknown |
| SC · same-speaker 3-shot | 95.6% | 13.1% | 76.2% | 1.0% | 22.8% | 52.4% | 7879 + 16658 unknown |
| SC · same-speaker 5-shot | 95.8% | 11.3% | 78.9% | 1.4% | 19.7% | 61.7% | 697 + 2208 unknown |
| SC · cross-speaker 10-way 1-shot | 62.6% | 46.8% | 20.4% | 4.0% | 75.5% | 6.7% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 3-shot | 70.9% | 40.0% | 26.1% | 3.9% | 70.0% | 10.3% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 5-shot | 71.8% | 39.5% | 27.6% | 3.6% | 68.8% | 11.0% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 10-shot | 64.5% | 46.4% | 17.3% | 3.5% | 79.2% | 6.8% | 20000 + 20000 unknown |
| MSWC test · multi-spk 10-way 1-shot | 75.5% | 35.1% | 30.0% | 3.3% | 66.7% | 12.2% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 3-shot | 86.8% | 23.9% | 47.6% | 2.5% | 50.0% | 21.7% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 89.5% | 21.1% | 54.7% | 2.2% | 43.0% | 26.0% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 10-shot | 91.1% | 19.2% | 58.9% | 2.0% | 39.1% | 29.7% | 20000 + 40000 unknown |
| Invented names (synthetic) · same-voice 10-way 5-shot | 99.0% | 5.7% | 94.0% | 0.5% | 5.5% | 84.9% | 4800 + 4320 unknown |
| Invented names (synthetic) · cross-voice 10-way 5-shot | 73.5% | 39.0% | 26.8% | 3.5% | 69.7% | 12.3% | 10000 + 9000 unknown |
| MSWC test · multi-spk 20-way 5-shot | 83.7% | 27.2% | 42.6% | 2.8% | 54.6% | 20.6% | 10000 + 10000 unknown |
| MSWC test · multi-spk 50-way 5-shot | 72.4% | 37.8% | 27.3% | 3.5% | 69.2% | 10.9% | 25000 + 10000 unknown |
| MSWC test · multi-spk 100-way 5-shot | 62.7% | 46.2% | 17.3% | 3.7% | 78.9% | 5.4% | 50000 + 10000 unknown |

## Deployable operating point (threshold fixed on dev data)

One threshold per margin setting, calibrated for 5% FAR on the **dev** tasks, then applied unchanged to every test task. This is what a device would actually experience; the FAR column shows how well the dev calibration transfers.

| Task | margin 0 (τ=0.799): FAR / accept / subst | margin 0.03 (τ=0.796): FAR / accept / subst | margin 0.06 (τ=0.793): FAR / accept / subst | margin 0.1 (τ=0.784): FAR / accept / subst |
|---|---|---|---|---|
| SC · same-speaker 1-shot | 13.4% / 74.9% / 4.0% | 12.4% / 73.7% / 2.8% | 11.5% / 71.8% / 1.9% | 10.5% / 68.2% / 1.2% |
| SC · same-speaker 3-shot | 14.8% / 88.1% / 1.7% | 13.9% / 86.8% / 0.9% | 12.8% / 84.8% / 0.5% | 11.6% / 80.4% / 0.3% |
| SC · same-speaker 5-shot | 11.9% / 89.1% / 2.2% | 10.6% / 87.2% / 1.0% | 9.9% / 83.8% / 0.3% | 9.2% / 80.2% / 0.1% |
| SC · cross-speaker 10-way 1-shot | 5.3% / 21.2% / 4.3% | 5.4% / 21.4% / 3.9% | 5.3% / 21.2% / 3.5% | 5.4% / 21.6% / 3.1% |
| SC · cross-speaker 10-way 3-shot | 5.9% / 28.2% / 4.4% | 5.9% / 28.2% / 3.8% | 5.8% / 28.0% / 3.3% | 5.9% / 27.7% / 2.7% |
| SC · cross-speaker 10-way 5-shot | 6.0% / 30.0% / 4.1% | 6.1% / 29.9% / 3.5% | 6.0% / 29.6% / 3.0% | 6.3% / 29.1% / 2.5% |
| SC · cross-speaker 10-way 10-shot | 6.0% / 19.2% / 4.3% | 6.1% / 19.4% / 4.1% | 6.1% / 19.3% / 3.7% | 6.1% / 19.4% / 3.2% |
| MSWC test · multi-spk 10-way 1-shot | 1.7% / 16.9% / 1.3% | 1.8% / 17.4% / 1.2% | 1.9% / 17.9% / 1.2% | 2.1% / 19.1% / 1.1% |
| MSWC test · multi-spk 10-way 3-shot | 2.3% / 33.8% / 1.4% | 2.3% / 34.3% / 1.2% | 2.4% / 34.7% / 1.1% | 2.6% / 36.0% / 0.9% |
| MSWC test · multi-spk 10-way 5-shot | 2.5% / 40.6% / 1.2% | 2.6% / 41.3% / 0.9% | 2.6% / 41.6% / 0.7% | 2.8% / 43.2% / 0.6% |
| MSWC test · multi-spk 10-way 10-shot | 2.8% / 47.4% / 1.3% | 2.8% / 47.9% / 1.1% | 2.8% / 48.3% / 0.9% | 3.1% / 49.6% / 0.6% |
| MSWC test · multi-spk 20-way 5-shot | 4.3% / 40.0% / 2.6% | 4.4% / 40.2% / 2.1% | 4.4% / 40.2% / 1.6% | 4.6% / 40.5% / 1.1% |
| MSWC test · multi-spk 50-way 5-shot | 10.2% / 39.0% / 6.4% | 9.6% / 38.2% / 5.1% | 8.6% / 36.8% / 3.7% | 7.8% / 34.4% / 2.3% |
| MSWC test · multi-spk 100-way 5-shot | 18.4% / 37.4% / 11.8% | 15.9% / 35.4% / 8.5% | 13.0% / 32.3% / 5.8% | 9.5% / 27.0% / 3.2% |
