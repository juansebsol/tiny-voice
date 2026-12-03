# firmware/

| Folder | What it is |
|---|---|
| `tiny_voice_ptt/` | Minimal push-to-talk test sketch for the M5Stack Core2: press A, speak, see the prediction, timing and memory |

**Status:** reference code. It has not been compiled yet. It needs the Arduino library that *you* export from Edge Impulse after training (docs/TRAINING.md §15–16), and its `#include` must match that library's header name.

Build it with your existing toolchain, or with `arduino-cli`, which needs no Python. The exact steps are in TRAINING.md §16.

Once it works on its own, fold it into the home-automation firmware (§18).
