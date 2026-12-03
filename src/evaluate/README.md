# src/evaluate/

Reserved for the real-world evaluation phase (docs/TRAINING.md §17). Nothing lives here yet, on purpose: there is no model to evaluate until you have trained one yourself.

Planned:

- **Human recordings.** Clips recorded with the Core2 microphone go in `recordings/<label>/*.wav`, then through the same `dataset:validate` checks, then into Edge Impulse as extra *testing* samples with `source=human` metadata.
- **Offline scoring.** Edge Impulse can export the impulse as a WebAssembly package that runs in Node.js. A TypeScript script here could then score every local test file and print a confusion matrix, with no Python involved.
