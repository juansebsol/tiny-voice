# models/

Trained model artifacts, exported from Edge Impulse (see docs/TRAINING.md §15 and §19). Suggested layout:

```text
models/
├── v1/
│   ├── NOTES.md                  what changed, settings, metrics (see TRAINING.md §17)
│   ├── tiny-voice-int8.tflite    Dashboard → Download block output (int8)
│   └── *.zip                     Arduino library export (git-ignored, re-downloadable)
└── hf/                           what gets published to Hugging Face (§19)
    ├── README.md                 model card
    └── tiny-voice-int8.tflite
```

Remember the difference between the two things that get stored here. The **architecture** is the recipe: the layer types and sizes. The **weights** are the numbers that training learned. A `.tflite` file contains both.
