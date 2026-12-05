# Few-shot evaluation: cmp-ge2e-128

Checkpoint `best` (step 4800), 74,304 weights (~73 KB as int8), 4.05M multiply-adds per clip, 128-d embedding, features logmel-v1. Generated 2026-12-04T05:31:14.124Z.

All words and speakers below were **never seen in training**. *Accept* = recognised as the right word, *subst* = recognised as the wrong word, *reject* = returned unknown, at the threshold where 5% (or 1%) of unknown-word queries are wrongly accepted. Invented-name rows are **synthetic** (Kokoro voices).

Quick comparison run (--clean-only): no int8, noisy-query or confusable-name sections.

## Trained encoder (cmp-ge2e-128)

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 1-shot | 90.2% | 19.9% | 60.0% | 2.0% | 38.0% | 30.8% | 30248 + 32927 unknown |
| SC · same-speaker 3-shot | 95.8% | 12.8% | 78.3% | 1.0% | 20.7% | 56.1% | 7879 + 16658 unknown |
| SC · same-speaker 5-shot | 97.0% | 10.9% | 82.1% | 1.0% | 16.9% | 68.9% | 697 + 2208 unknown |
| SC · cross-speaker 10-way 1-shot | 62.5% | 47.1% | 20.1% | 4.0% | 75.9% | 7.8% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 3-shot | 71.6% | 39.5% | 27.6% | 3.8% | 68.6% | 11.5% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 5-shot | 72.6% | 38.9% | 28.0% | 3.4% | 68.6% | 12.9% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 10-shot | 64.2% | 46.6% | 17.6% | 3.6% | 78.8% | 7.5% | 20000 + 20000 unknown |
| MSWC test · multi-spk 10-way 1-shot | 76.7% | 33.7% | 33.2% | 3.4% | 63.4% | 13.8% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 3-shot | 88.1% | 22.1% | 52.4% | 2.5% | 45.2% | 26.4% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 90.8% | 19.3% | 58.9% | 2.1% | 39.0% | 29.7% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 10-shot | 92.5% | 17.4% | 63.2% | 1.9% | 34.8% | 33.1% | 20000 + 40000 unknown |
| Invented names (synthetic) · same-voice 10-way 5-shot | 99.3% | 3.4% | 97.5% | 0.4% | 2.1% | 92.4% | 4800 + 4320 unknown |
| Invented names (synthetic) · cross-voice 10-way 5-shot | 78.8% | 34.0% | 33.0% | 3.1% | 63.8% | 17.2% | 10000 + 9000 unknown |
| MSWC test · multi-spk 20-way 5-shot | 85.3% | 25.2% | 46.9% | 2.6% | 50.5% | 22.1% | 10000 + 10000 unknown |
| MSWC test · multi-spk 50-way 5-shot | 75.0% | 35.1% | 30.0% | 3.2% | 66.9% | 11.4% | 25000 + 10000 unknown |
| MSWC test · multi-spk 100-way 5-shot | 65.3% | 43.8% | 20.9% | 3.9% | 75.2% | 6.5% | 50000 + 10000 unknown |

## Deployable operating point (threshold fixed on dev data)

One threshold per margin setting, calibrated for 5% FAR on the **dev** tasks, then applied unchanged to every test task. This is what a device would actually experience; the FAR column shows how well the dev calibration transfers.

| Task | margin 0 (τ=0.743): FAR / accept / subst | margin 0.03 (τ=0.739): FAR / accept / subst | margin 0.06 (τ=0.735): FAR / accept / subst | margin 0.1 (τ=0.725): FAR / accept / subst |
|---|---|---|---|---|
| SC · same-speaker 1-shot | 13.7% / 75.4% / 4.0% | 12.7% / 74.7% / 2.8% | 11.8% / 73.2% / 2.0% | 10.7% / 70.7% / 1.3% |
| SC · same-speaker 3-shot | 16.4% / 89.2% / 1.8% | 15.6% / 88.4% / 1.0% | 14.7% / 86.7% / 0.6% | 13.0% / 83.3% / 0.4% |
| SC · same-speaker 5-shot | 12.5% / 90.5% / 1.3% | 11.5% / 89.4% / 1.1% | 10.8% / 87.2% / 0.6% | 10.0% / 82.6% / 0.3% |
| SC · cross-speaker 10-way 1-shot | 4.5% / 19.1% / 3.6% | 4.6% / 19.4% / 3.5% | 4.8% / 19.7% / 3.3% | 4.9% / 20.4% / 3.0% |
| SC · cross-speaker 10-way 3-shot | 5.4% / 28.4% / 4.0% | 5.5% / 28.6% / 3.6% | 5.6% / 28.7% / 3.2% | 5.8% / 29.2% / 2.7% |
| SC · cross-speaker 10-way 5-shot | 5.6% / 29.7% / 3.7% | 5.7% / 29.9% / 3.4% | 5.8% / 30.2% / 3.0% | 6.0% / 30.3% / 2.5% |
| SC · cross-speaker 10-way 10-shot | 5.6% / 18.7% / 4.1% | 5.8% / 18.9% / 3.8% | 5.9% / 19.1% / 3.5% | 5.9% / 19.1% / 3.0% |
| MSWC test · multi-spk 10-way 1-shot | 1.3% / 16.1% / 1.0% | 1.4% / 16.7% / 1.0% | 1.4% / 17.4% / 1.0% | 1.7% / 19.1% / 1.0% |
| MSWC test · multi-spk 10-way 3-shot | 1.9% / 35.6% / 1.2% | 2.0% / 36.5% / 1.0% | 2.1% / 37.4% / 0.9% | 2.4% / 39.5% / 0.9% |
| MSWC test · multi-spk 10-way 5-shot | 2.3% / 44.2% / 1.1% | 2.4% / 45.0% / 0.9% | 2.5% / 45.8% / 0.8% | 2.8% / 47.6% / 0.7% |
| MSWC test · multi-spk 10-way 10-shot | 2.8% / 51.5% / 1.3% | 2.9% / 52.4% / 1.0% | 3.0% / 53.0% / 0.9% | 3.3% / 54.6% / 0.6% |
| MSWC test · multi-spk 20-way 5-shot | 4.0% / 43.4% / 2.3% | 4.2% / 44.0% / 1.9% | 4.3% / 44.1% / 1.5% | 4.8% / 44.8% / 1.0% |
| MSWC test · multi-spk 50-way 5-shot | 10.3% / 42.8% / 6.1% | 10.2% / 42.4% / 4.9% | 9.6% / 41.5% / 3.6% | 9.0% / 39.5% / 2.4% |
| MSWC test · multi-spk 100-way 5-shot | 18.0% / 40.6% / 11.4% | 16.3% / 38.9% / 8.7% | 14.1% / 36.3% / 6.1% | 10.7% / 31.6% / 3.4% |
