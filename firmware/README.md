# firmware/

A PlatformIO project for the M5Stack Core2 (original ESP32), plus the portable tiny-voice engine. The full guide is [docs/DEVICE.md](../docs/DEVICE.md).

| Path | What it is |
|---|---|
| `src/main.cpp` | The Core2 app: enrol names by voice, recognise them, manage them; serial commands and JSON events |
| `lib/tiny_voice/` | The engine: front end, int8 encoder, matcher, vocabulary. Portable C++, no Arduino dependency |
| `lib/tiny_voice/src/tv_model_data.*`, `tv_frontend_tables.cpp` | **Generated** by `npm run device:export` from the trained encoder; don't edit |
| `test/host_test.cpp`, `test/golden_data.h` | The host test: the engine compiled on the Mac and checked bit for bit against TypeScript (`npm run device:test`). `golden_data.h` is generated |
| `platformio.ini` | The `core2` build. `-ffp-contract=off` keeps float32 results identical to TypeScript |
| `tiny_voice_ptt/` | The original fixed-vocabulary push-to-talk sketch for the Edge Impulse baseline (TRAINING.md §16) |

Build and flash. Flashing replaces whatever firmware the Core2 runs now.

```bash
pio run -e core2 -t upload
```

Open the serial monitor:

```bash
pio device monitor -b 115200
```
