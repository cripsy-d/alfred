# Hey Alfred wake-word model

`hey_alfred.onnx` is the custom OpenWakeWord-compatible wake-word model from [AdityaManojA/ALFRED-MK](https://github.com/AdityaManojA/ALFRED-MK/blob/main/alfred.onnx). The upstream project describes this model as detecting “Hey Alfred.” The model's ONNX input and output shapes were checked against OpenWakeWord's runtime, and the runtime successfully loaded it locally.

## Attribution and license

Copyright and attribution: Aditya Manoj, [ALFRED-MK](https://github.com/AdityaManojA/ALFRED-MK).

The upstream project identifies its license as [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/). The model is included here under that attribution and non-commercial license. Review the upstream license before using or redistributing it commercially.

## Accuracy

The model was smoke-tested for loading and inference through the installed OpenWakeWord runtime. It has not been independently evaluated here with recorded “Hey Alfred” speech or against false activations. The default threshold is `0.7`; adjust `ALFRED_WAKE_THRESHOLD` in `.env` if needed.
