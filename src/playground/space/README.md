---
title: tiny-voice
emoji: 🎙️
colorFrom: indigo
colorTo: green
sdk: static
pinned: false
license: apache-2.0
short_description: Teach it words by voice, recognised offline in your browser
models:
  - juansebsol/tiny-voice
tags:
  - keyword-spotting
  - tinyml
  - esp32
  - audio
---

# tiny-voice: teach it a word with your voice

Say a word 8 times, then say it again and watch it get recognised. Words it wasn't taught get "Not sure". The model knows no words until you teach it some.

This is the int8 engine from an M5Stack Core2 voice project (original ESP32, about 73 KB of weights), running **entirely in your browser**. The page shows every step: the sound, the spectrogram the model sees, the 64-number fingerprint, and the comparison.

**How to use it:** press "Turn on the microphone" and allow it. Press "+ Teach a word", type a name and record 8 takes. Then press Listen (or Space) and say a word. Use Chrome, Edge or Safari, and speak close to the microphone.

**Privacy:** your recordings never leave this page. They are processed in memory and dropped. Taught words are kept in your browser's storage as names and 64 numbers each, never audio.

**Good to know:**
- It works best for the voice that taught the word. Other people saying it are accepted only about a third of the time.
- Background conversation hurts. Longer names with hard consonants work better than short, soft ones.

The model, its measured accuracy and its limits are on the [model page](https://huggingface.co/juansebsol/tiny-voice). Code, firmware and training: [github.com/juansebsol/tiny-voice](https://github.com/juansebsol/tiny-voice).
