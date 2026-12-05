# Device export: ge2e-64

Checkpoint `best` (step 11200). Generated 2026-12-05T05:22:07.633Z. The "device" numbers come from the exact integer arithmetic the ESP32 runs (src/device/engine.ts), not a simulation.

- Weights: 72,640 bytes (int8 weights, int32 biases, float32 multipliers; float32 head scales and bias).
- Activation buffers: 2 × 32,000 bytes (int8, ping-pong).
- Embedding cosine, float model vs device arithmetic: mean 0.9989, min 0.9747 over 38,925 test clips.

| Test task | Float: closed-set / accept @5% FAR | Device int8: closed-set / accept @5% FAR |
|---|---|---|
| SC · same-speaker 5-shot | 97.4% / 85.7% | 97.1% / 85.7% |
| SC · cross-speaker 10-way 5-shot | 75.9% / 33.7% | 75.7% / 33.4% |
| MSWC test · multi-spk 10-way 5-shot | 92.8% / 66.7% | 92.7% / 66.7% |

**Default decision rule** (built into the firmware): threshold 0.787, margin 0.06, calibrated for 5% false accepts on same-speaker *dev* data. On the same-speaker *test* task (5 recordings): real false-accept rate 4.6%, accept 83.4%, wrong word 0.4%.
