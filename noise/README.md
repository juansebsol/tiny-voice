# noise/

Optional real background recordings, mixed under the speech and used as silence samples. If this folder holds no WAV files, the generator uses only procedural noise (white, pink, brown, mains hum, fan).

- Put `.wav` files here, in any sample rate or channel count. They are resampled to 16 kHz mono automatically. Subfolders are fine.
- Each file is cut along its timeline: training uses the first ~71%, validation the next ~14%, testing the last ~14%. The same stretch of noise never appears in two splits.
- Each file must be at least ~14 s long. Shorter files are skipped with a warning.
- Keep the total to a few minutes. Every file is loaded into memory.
- Changing the files here does not change the config hash. If you add noise after generating, run `npm run generate -- --clean` so the whole dataset uses the same noise.

Everything in this folder except this README is git-ignored.

## Where to get noise, and what you may do with it

Check the license of anything you add **before** you redistribute the dataset or the model.

| Source | License (as checked 2026-12) | Notes |
|---|---|---|
| Your own room, recorded with the Core2 | Yours | Best match to real conditions. Record 1–2 minutes of TV, kitchen, fan, and quiet room |
| [Speech Commands v0.02](https://research.google/blog/launching-the-speech-commands-dataset/) `_background_noise_/` | CC BY 4.0 | Six ~1 min files (running tap, exercise bike, white/pink noise, …). Attribution required |
| [MUSAN](https://www.openslr.org/17/) `noise/` | CC BY 4.0 | Large (~11 GB in total). Copy only a handful of files |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | CC BY-NC 3.0 | **Non-commercial only.** Clips are 5 s, too short for this pipeline |
| [DEMAND](https://zenodo.org/records/1227121) | CC BY-SA 3.0 / CC BY 4.0 (the page contradicts itself) | Treat as share-alike to be safe |
