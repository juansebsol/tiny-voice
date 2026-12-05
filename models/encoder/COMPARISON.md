# Encoder comparison

Generated 2026-12-04T16:24:21.806Z by `npm run encoder:compare` from each run's report.json. Accept = recognised as the right word at a 5% false-accept rate; all words and speakers unseen in training. Same-budget runs share every setting except the one being compared.

| Run | Loss | Dim | Weights | Steps (best) | Same spk 1-shot accept | Same spk 5-shot closed-set | Same spk 5-shot accept | Cross spk 5-shot accept | MSWC 10 names accept | MSWC 100 names closed-set | Invented, cross-voice accept | Mean accept, all tasks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cmp-ge2e-128 | ge2e | 128 | 74,304 | 4,800 (4,800) | 60.0% | 97.0% | 82.1% | 28.0% | 58.9% | 65.3% | 33.0% | 46.8% |
| cmp-ge2e-32 | ge2e | 32 | 61,920 | 4,800 (4,800) | 59.5% | 96.0% | 83.6% | 27.1% | 57.5% | 64.1% | 34.1% | 46.0% |
| cmp-ge2e-64 | ge2e | 64 | 66,048 | 4,800 (4,800) | 59.7% | 96.3% | 81.8% | 27.4% | 58.4% | 65.2% | 35.0% | 46.4% |
| cmp-softmax-64 | softmax | 64 | 66,048 | 4,800 (4,800) | 59.5% | 95.8% | 78.9% | 27.6% | 54.7% | 62.7% | 26.8% | 44.1% |
| cmp-triplet-64 | triplet | 64 | 66,048 | 4,800 (4,800) | 51.8% | 96.0% | 76.2% | 21.1% | 47.8% | 56.6% | 27.7% | 39.4% |
| ge2e-64 | ge2e | 64 | 66,048 | 12,000 (11,200) | 67.0% | 97.4% | 85.7% | 33.7% | 67.7% | 72.0% | 40.6% | 53.5% |
