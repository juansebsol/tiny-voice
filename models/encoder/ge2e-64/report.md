# Few-shot evaluation: ge2e-64

Checkpoint `best` (step 11200), 66,048 weights (~65 KB as int8), 4.04M multiply-adds per clip, 64-d embedding, features logmel-v1. Generated 2026-12-04T03:46:31.391Z.

All words and speakers below were **never seen in training**. *Accept* = recognised as the right word, *subst* = recognised as the wrong word, *reject* = returned unknown, at the threshold where 5% (or 1%) of unknown-word queries are wrongly accepted. Invented-name rows are **synthetic** (Kokoro voices).

int8 simulation (BN folded, per-channel int8 weights, int8 activations calibrated on MSWC dev clips): embedding cosine vs float32 mean 0.9988, min 0.9399; int8 weights 63,936 B + int32 biases 4,352 B + scales 4,352 B.

## Trained encoder (ge2e-64)

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 1-shot | 91.6% | 17.6% | 67.0% | 1.9% | 31.1% | 40.1% | 30248 + 32927 unknown |
| SC · same-speaker 3-shot | 96.5% | 11.0% | 83.0% | 0.8% | 16.1% | 64.4% | 7879 + 16658 unknown |
| SC · same-speaker 5-shot | 97.4% | 10.0% | 85.7% | 0.6% | 13.8% | 73.7% | 697 + 2208 unknown |
| SC · cross-speaker 10-way 1-shot | 65.8% | 43.0% | 24.9% | 3.9% | 71.3% | 10.5% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 3-shot | 75.1% | 35.5% | 32.6% | 3.6% | 63.8% | 14.2% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 5-shot | 75.9% | 35.1% | 33.7% | 3.1% | 63.2% | 16.4% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 10-shot | 69.2% | 41.9% | 23.9% | 4.1% | 72.0% | 10.4% | 20000 + 20000 unknown |
| MSWC test · multi-spk 10-way 1-shot | 80.5% | 29.5% | 41.2% | 3.1% | 55.7% | 18.7% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 3-shot | 90.4% | 18.9% | 61.1% | 2.1% | 36.7% | 32.1% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 93.0% | 16.0% | 67.7% | 1.8% | 30.5% | 38.8% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 10-shot | 94.4% | 14.2% | 71.9% | 1.6% | 26.5% | 43.0% | 20000 + 40000 unknown |
| Invented names (synthetic) · same-voice 10-way 5-shot | 99.4% | 3.0% | 97.8% | 0.4% | 1.8% | 94.1% | 4800 + 4320 unknown |
| Invented names (synthetic) · cross-voice 10-way 5-shot | 82.2% | 31.0% | 40.6% | 2.8% | 56.6% | 22.1% | 10000 + 9000 unknown |
| MSWC test · multi-spk 20-way 5-shot | 88.4% | 20.6% | 57.7% | 2.5% | 39.8% | 30.2% | 10000 + 10000 unknown |
| MSWC test · multi-spk 50-way 5-shot | 79.8% | 29.8% | 39.7% | 3.2% | 57.1% | 18.3% | 25000 + 10000 unknown |
| MSWC test · multi-spk 100-way 5-shot | 72.0% | 37.5% | 28.0% | 3.4% | 68.6% | 9.8% | 50000 + 10000 unknown |

## Trained encoder (ge2e-64) — int8 weights + activations (simulated)

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 1-shot | 91.6% | 17.6% | 67.1% | 1.9% | 31.0% | 40.1% | 30248 + 32927 unknown |
| SC · same-speaker 3-shot | 96.7% | 11.0% | 83.0% | 0.7% | 16.2% | 63.9% | 7879 + 16658 unknown |
| SC · same-speaker 5-shot | 97.3% | 10.0% | 85.4% | 0.6% | 14.1% | 72.2% | 697 + 2208 unknown |
| SC · cross-speaker 10-way 1-shot | 65.7% | 43.0% | 24.9% | 3.8% | 71.2% | 10.6% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 3-shot | 74.9% | 35.7% | 32.5% | 3.6% | 64.0% | 14.1% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 5-shot | 75.9% | 35.2% | 33.3% | 3.0% | 63.7% | 16.2% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 10-shot | 69.2% | 41.8% | 23.9% | 4.0% | 72.0% | 10.4% | 20000 + 20000 unknown |
| MSWC test · multi-spk 10-way 1-shot | 80.4% | 29.6% | 41.3% | 3.1% | 55.6% | 18.4% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 3-shot | 90.5% | 18.9% | 61.1% | 2.2% | 36.8% | 32.0% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 93.0% | 16.0% | 67.8% | 1.7% | 30.5% | 38.9% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 10-shot | 94.5% | 14.1% | 71.9% | 1.6% | 26.5% | 43.5% | 20000 + 40000 unknown |
| Invented names (synthetic) · same-voice 10-way 5-shot | 99.4% | 3.0% | 97.9% | 0.4% | 1.7% | 94.3% | 4800 + 4320 unknown |
| Invented names (synthetic) · cross-voice 10-way 5-shot | 82.0% | 31.3% | 39.8% | 2.7% | 57.5% | 21.6% | 10000 + 9000 unknown |
| MSWC test · multi-spk 20-way 5-shot | 88.6% | 20.6% | 57.5% | 2.5% | 40.0% | 30.4% | 10000 + 10000 unknown |
| MSWC test · multi-spk 50-way 5-shot | 79.9% | 29.8% | 39.7% | 3.2% | 57.1% | 18.4% | 25000 + 10000 unknown |
| MSWC test · multi-spk 100-way 5-shot | 72.0% | 37.5% | 28.1% | 3.4% | 68.6% | 9.9% | 50000 + 10000 unknown |

## Trained encoder (ge2e-64) — noisy queries: babble (other people talking) 10 dB SNR

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 3-shot | 80.1% | 33.0% | 38.5% | 2.0% | 59.6% | 21.1% | 7879 + 16658 unknown |
| SC · cross-speaker 10-way 5-shot | 58.9% | 50.5% | 17.8% | 3.4% | 78.8% | 7.8% | 20000 + 20000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 78.8% | 31.7% | 40.6% | 2.7% | 56.6% | 20.8% | 20000 + 40000 unknown |

## Trained encoder (ge2e-64) — noisy queries: babble 5 dB SNR

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 3-shot | 67.0% | 44.7% | 24.5% | 2.6% | 72.8% | 11.6% | 7879 + 16658 unknown |
| SC · cross-speaker 10-way 5-shot | 48.2% | 59.3% | 12.1% | 3.9% | 84.0% | 4.9% | 20000 + 20000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 64.9% | 44.1% | 25.1% | 3.4% | 71.6% | 11.7% | 20000 + 40000 unknown |

## Trained encoder (ge2e-64) — noisy queries: babble 0 dB SNR

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 3-shot | 47.1% | 60.1% | 13.6% | 3.3% | 83.0% | 6.1% | 7879 + 16658 unknown |
| SC · cross-speaker 10-way 5-shot | 34.6% | 70.2% | 6.5% | 4.1% | 89.4% | 2.4% | 20000 + 20000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 45.6% | 60.7% | 12.5% | 4.1% | 83.4% | 5.0% | 20000 + 40000 unknown |

## Trained encoder (ge2e-64) — noisy queries: household noise (taps, dishes, fan, hum) 5 dB SNR

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 3-shot | 87.7% | 24.6% | 53.2% | 1.7% | 45.1% | 33.0% | 7879 + 16658 unknown |
| SC · cross-speaker 10-way 5-shot | 65.5% | 44.4% | 22.9% | 3.3% | 73.9% | 9.9% | 20000 + 20000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 85.2% | 25.4% | 49.5% | 2.5% | 48.1% | 25.0% | 20000 + 40000 unknown |

## Untrained encoder (same network, random weights)

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 1-shot | 22.5% | 80.3% | 4.1% | 4.4% | 91.6% | 1.7% | 30248 + 32927 unknown |
| SC · same-speaker 3-shot | 29.4% | 74.9% | 4.8% | 4.5% | 90.7% | 1.7% | 7879 + 16658 unknown |
| SC · same-speaker 5-shot | 50.1% | 57.0% | 15.5% | 4.0% | 80.5% | 7.5% | 697 + 2208 unknown |
| SC · cross-speaker 10-way 1-shot | 12.3% | 89.0% | 0.8% | 4.4% | 94.8% | 0.2% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 3-shot | 13.2% | 88.1% | 0.9% | 4.7% | 94.4% | 0.2% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 5-shot | 14.0% | 87.5% | 1.0% | 5.0% | 94.1% | 0.2% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 10-shot | 12.8% | 88.4% | 0.9% | 5.1% | 94.0% | 0.2% | 20000 + 20000 unknown |
| MSWC test · multi-spk 10-way 1-shot | 17.4% | 84.7% | 1.7% | 4.2% | 94.0% | 0.5% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 3-shot | 21.3% | 82.1% | 1.9% | 4.2% | 93.8% | 0.5% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 22.8% | 81.0% | 2.1% | 4.3% | 93.5% | 0.7% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 10-shot | 24.4% | 79.9% | 2.2% | 4.3% | 93.5% | 0.7% | 20000 + 40000 unknown |
| Invented names (synthetic) · same-voice 10-way 5-shot | 31.2% | 73.3% | 5.4% | 4.5% | 90.1% | 2.3% | 4800 + 4320 unknown |
| Invented names (synthetic) · cross-voice 10-way 5-shot | 15.8% | 86.0% | 1.0% | 4.7% | 94.3% | 0.3% | 10000 + 9000 unknown |
| MSWC test · multi-spk 20-way 5-shot | 13.6% | 87.8% | 1.1% | 4.5% | 94.4% | 0.3% | 10000 + 10000 unknown |
| MSWC test · multi-spk 50-way 5-shot | 7.1% | 93.3% | 0.6% | 4.9% | 94.5% | 0.2% | 25000 + 10000 unknown |
| MSWC test · multi-spk 100-way 5-shot | 4.1% | 96.0% | 0.4% | 5.2% | 94.5% | 0.1% | 50000 + 10000 unknown |

## Raw log-Mel cosine (no network)

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 1-shot | 31.5% | 71.8% | 9.0% | 3.8% | 87.1% | 2.2% | 30248 + 32927 unknown |
| SC · same-speaker 3-shot | 36.3% | 68.2% | 9.8% | 3.5% | 86.6% | 3.9% | 7879 + 16658 unknown |
| SC · same-speaker 5-shot | 52.2% | 54.5% | 17.5% | 4.7% | 77.8% | 7.2% | 697 + 2208 unknown |
| SC · cross-speaker 10-way 1-shot | 15.5% | 85.9% | 2.1% | 4.2% | 93.8% | 0.6% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 3-shot | 17.0% | 84.5% | 2.1% | 4.7% | 93.3% | 0.6% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 5-shot | 17.1% | 84.5% | 2.0% | 4.5% | 93.4% | 0.6% | 20000 + 20000 unknown |
| SC · cross-speaker 10-way 10-shot | 15.1% | 86.3% | 1.6% | 5.3% | 93.0% | 0.3% | 20000 + 20000 unknown |
| MSWC test · multi-spk 10-way 1-shot | 26.0% | 78.6% | 3.4% | 4.2% | 92.4% | 1.1% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 3-shot | 35.4% | 72.1% | 4.2% | 4.3% | 91.5% | 1.4% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 40.1% | 69.4% | 5.1% | 4.0% | 90.9% | 1.5% | 20000 + 40000 unknown |
| MSWC test · multi-spk 10-way 10-shot | 44.5% | 66.2% | 5.5% | 3.9% | 90.6% | 1.8% | 20000 + 40000 unknown |
| Invented names (synthetic) · same-voice 10-way 5-shot | 53.1% | 54.1% | 22.2% | 3.1% | 74.6% | 14.5% | 4800 + 4320 unknown |
| Invented names (synthetic) · cross-voice 10-way 5-shot | 29.4% | 74.2% | 4.0% | 3.9% | 92.1% | 1.2% | 10000 + 9000 unknown |
| MSWC test · multi-spk 20-way 5-shot | 30.6% | 75.8% | 3.4% | 3.9% | 92.7% | 0.9% | 10000 + 10000 unknown |
| MSWC test · multi-spk 50-way 5-shot | 19.4% | 83.7% | 1.6% | 4.9% | 93.5% | 0.5% | 25000 + 10000 unknown |
| MSWC test · multi-spk 100-way 5-shot | 14.0% | 87.9% | 1.0% | 4.9% | 94.1% | 0.3% | 50000 + 10000 unknown |

## MFCC + DTW templates (first 60 episodes per task; slow)

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 1-shot | 73.8% | 38.3% | 18.3% | 2.2% | 79.4% | 2.5% | 1308 + 1308 unknown |
| SC · same-speaker 3-shot | 89.4% | 22.9% | 59.1% | 1.0% | 40.0% | 42.4% | 1116 + 2060 unknown |
| SC · same-speaker 5-shot | 94.7% | 12.3% | 81.6% | 0.0% | 18.4% | 71.6% | 697 + 2208 unknown |
| SC · cross-speaker 10-way 1-shot | 26.6% | 76.2% | 2.1% | 4.5% | 93.4% | 0.4% | 3000 + 3000 unknown |
| SC · cross-speaker 10-way 3-shot | 38.0% | 68.2% | 3.6% | 4.3% | 92.1% | 1.0% | 3000 + 3000 unknown |
| SC · cross-speaker 10-way 5-shot | 40.3% | 66.2% | 3.9% | 3.5% | 92.6% | 1.1% | 3000 + 3000 unknown |
| SC · cross-speaker 10-way 10-shot | 31.3% | 73.6% | 4.3% | 4.6% | 91.2% | 1.0% | 3000 + 3000 unknown |
| MSWC test · multi-spk 10-way 1-shot | 45.4% | 60.7% | 11.5% | 3.8% | 84.7% | 3.8% | 3000 + 6000 unknown |
| MSWC test · multi-spk 10-way 3-shot | 59.3% | 52.2% | 13.6% | 4.0% | 82.4% | 4.5% | 3000 + 6000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 66.5% | 47.3% | 17.0% | 3.4% | 79.5% | 6.1% | 3000 + 6000 unknown |
| MSWC test · multi-spk 10-way 10-shot | 72.5% | 41.9% | 19.0% | 3.4% | 77.6% | 5.2% | 3000 + 6000 unknown |
| Invented names (synthetic) · same-voice 10-way 5-shot | 99.6% | 6.5% | 89.6% | 0.2% | 10.3% | 73.4% | 1200 + 1080 unknown |
| Invented names (synthetic) · cross-voice 10-way 5-shot | 80.2% | 34.7% | 26.2% | 3.0% | 70.8% | 6.8% | 3000 + 2700 unknown |

## Trained encoder (ge2e-64) on the same 60 episodes as DTW

| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |
|---|---|---|---|---|---|---|---|
| SC · same-speaker 1-shot | 93.2% | 18.0% | 70.3% | 1.0% | 28.7% | 46.2% | 1308 + 1308 unknown |
| SC · same-speaker 3-shot | 96.5% | 10.0% | 86.4% | 0.4% | 13.3% | 72.0% | 1116 + 2060 unknown |
| SC · same-speaker 5-shot | 97.4% | 10.0% | 85.7% | 0.6% | 13.8% | 73.7% | 697 + 2208 unknown |
| SC · cross-speaker 10-way 1-shot | 63.8% | 44.0% | 24.3% | 4.0% | 71.7% | 10.9% | 3000 + 3000 unknown |
| SC · cross-speaker 10-way 3-shot | 76.2% | 35.0% | 33.7% | 3.8% | 62.5% | 16.0% | 3000 + 3000 unknown |
| SC · cross-speaker 10-way 5-shot | 77.7% | 33.7% | 36.6% | 3.8% | 59.6% | 21.0% | 3000 + 3000 unknown |
| SC · cross-speaker 10-way 10-shot | 68.2% | 43.1% | 20.9% | 3.6% | 75.5% | 10.0% | 3000 + 3000 unknown |
| MSWC test · multi-spk 10-way 1-shot | 79.4% | 30.2% | 39.4% | 2.9% | 57.7% | 19.2% | 3000 + 6000 unknown |
| MSWC test · multi-spk 10-way 3-shot | 90.2% | 19.4% | 59.3% | 2.2% | 38.6% | 30.9% | 3000 + 6000 unknown |
| MSWC test · multi-spk 10-way 5-shot | 93.1% | 15.3% | 68.5% | 1.8% | 29.7% | 39.3% | 3000 + 6000 unknown |
| MSWC test · multi-spk 10-way 10-shot | 94.2% | 14.3% | 72.2% | 1.8% | 26.0% | 43.5% | 3000 + 6000 unknown |
| Invented names (synthetic) · same-voice 10-way 5-shot | 97.7% | 6.5% | 92.7% | 1.4% | 5.9% | 81.3% | 1200 + 1080 unknown |
| Invented names (synthetic) · cross-voice 10-way 5-shot | 82.5% | 30.6% | 42.0% | 2.9% | 55.0% | 21.2% | 3000 + 2700 unknown |

## Deployable operating point (threshold fixed on dev data)

One threshold per margin setting, calibrated for 5% FAR on the **dev** tasks, then applied unchanged to every test task. This is what a device would actually experience; the FAR column shows how well the dev calibration transfers.

| Task | margin 0 (τ=0.715): FAR / accept / subst | margin 0.03 (τ=0.713): FAR / accept / subst | margin 0.06 (τ=0.709): FAR / accept / subst | margin 0.1 (τ=0.701): FAR / accept / subst |
|---|---|---|---|---|
| SC · same-speaker 1-shot | 12.3% / 78.9% / 3.3% | 11.7% / 78.2% / 2.4% | 11.1% / 77.1% / 1.8% | 10.2% / 75.0% / 1.2% |
| SC · same-speaker 3-shot | 14.9% / 90.9% / 1.3% | 14.3% / 90.3% / 0.9% | 13.4% / 88.9% / 0.5% | 12.2% / 86.7% / 0.3% |
| SC · same-speaker 5-shot | 12.0% / 91.5% / 1.3% | 11.5% / 90.1% / 0.9% | 11.1% / 88.8% / 0.6% | 10.0% / 85.7% / 0.1% |
| SC · cross-speaker 10-way 1-shot | 4.6% / 23.9% / 3.6% | 4.7% / 24.0% / 3.3% | 4.7% / 24.3% / 3.1% | 4.9% / 24.7% / 2.8% |
| SC · cross-speaker 10-way 3-shot | 5.5% / 33.9% / 3.8% | 5.6% / 33.9% / 3.4% | 5.5% / 33.8% / 3.0% | 5.6% / 34.0% / 2.5% |
| SC · cross-speaker 10-way 5-shot | 5.7% / 35.3% / 3.4% | 5.8% / 35.4% / 3.1% | 5.9% / 35.4% / 2.7% | 6.1% / 35.6% / 2.3% |
| SC · cross-speaker 10-way 10-shot | 5.1% / 24.1% / 4.1% | 5.2% / 24.2% / 3.8% | 5.4% / 24.4% / 3.4% | 5.5% / 24.4% / 2.9% |
| MSWC test · multi-spk 10-way 1-shot | 1.2% / 21.0% / 0.9% | 1.3% / 21.4% / 0.9% | 1.3% / 21.9% / 0.9% | 1.5% / 23.2% / 0.8% |
| MSWC test · multi-spk 10-way 3-shot | 1.8% / 43.0% / 0.9% | 1.9% / 43.4% / 0.8% | 2.0% / 44.0% / 0.8% | 2.2% / 45.4% / 0.6% |
| MSWC test · multi-spk 10-way 5-shot | 2.0% / 51.2% / 0.9% | 2.1% / 51.7% / 0.8% | 2.1% / 52.4% / 0.7% | 2.3% / 53.7% / 0.5% |
| MSWC test · multi-spk 10-way 10-shot | 2.3% / 58.1% / 1.0% | 2.3% / 58.4% / 0.8% | 2.4% / 59.0% / 0.6% | 2.6% / 60.4% / 0.4% |
| MSWC test · multi-spk 20-way 5-shot | 3.3% / 51.3% / 1.9% | 3.4% / 51.7% / 1.6% | 3.5% / 51.8% / 1.3% | 3.8% / 52.5% / 1.0% |
| MSWC test · multi-spk 50-way 5-shot | 8.5% / 50.3% / 5.0% | 8.3% / 49.7% / 3.8% | 8.0% / 48.8% / 3.1% | 7.6% / 47.2% / 2.1% |
| MSWC test · multi-spk 100-way 5-shot | 16.5% / 48.3% / 9.0% | 15.0% / 46.8% / 6.8% | 13.2% / 44.5% / 5.0% | 10.9% / 40.2% / 3.1% |

## Confusable invented names (synthetic)

Each voice enrols all 20 invented names (5 takes each); remaining takes are matched closed-set (no rejection).

| Pair | A→B | B→A | Queries |
|---|---|---|---|
| jabba-dabba / jibba-jabba | 0.0% | 0.0% | 48 |
| zorblax / zorblix | 0.0% | 8.3% | 48 |
| tindra / tandra | 0.0% | 0.0% | 48 |

Most confused overall: zorblix → zorblax (8.3%), zorblix → wobblet (4.2%), ruxpin → blixtor (4.2%), blixtor → lumiflo (4.2%).
