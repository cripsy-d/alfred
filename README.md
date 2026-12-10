# Alfred

Alfred is a Windows desktop voice assistant with local wake-word detection and speech recognition, Gemini for cloud responses and tool selection, and spoken replies through Edge TTS.

## Features

- Local “Hey Alfred” wake-word detection with a custom OpenWakeWord ONNX model.
- Local speech-to-text with faster-whisper on the CPU.
- Gemini conversation and function calling for desktop and file tools.
- Speech output with Edge TTS and pygame.
- File search, folder creation, and file moves limited to Desktop, Documents, and Downloads.

## Setup

1. Install Python 3.11 or newer and the packages in `requirements.txt`:

   ```powershell
   py -m pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and add a Gemini API key created for the Gemini Developer API in Google AI Studio:

   ```text
   GEMINI_API_KEY=your_key_here
   ```

   Keep `.env` private. It is excluded by `.gitignore`.

3. Run Alfred:

   ```powershell
   py main.py
   ```

On first launch, OpenWakeWord may download its shared audio feature models. Alfred needs a working microphone and speaker. Gemini and Edge TTS need an internet connection; microphone capture, wake-word detection, and transcription run locally.

Say “Hey Alfred” to wake Alfred. Say “goodbye Alfred” or press Ctrl+C to exit.

## Configuration

Optional environment variables:

- `GEMINI_MODEL` changes the Gemini model (default: `gemini-3.5-flash-lite`).
- `ALFRED_VOICE` changes the Edge TTS voice (default: `en-GB-RyanNeural`).
- `ALFRED_WHISPER_MODEL` changes the local Whisper model (default: `tiny.en`).
- `ALFRED_WAKE_WORD` changes the wake model. By default Alfred loads `models/hey_alfred.onnx`; you can set this to a supported built-in model name or another compatible ONNX model path.
- `ALFRED_WAKE_THRESHOLD` changes wake sensitivity (default: `0.7`).

The bundled custom model comes from [AdityaManojA/ALFRED-MK](https://github.com/AdityaManojA/ALFRED-MK) and is attributed under that project's CC BY-NC 4.0 license; see [models/README.md](models/README.md). The model's authors describe it as a “Hey Alfred” detector. Its accuracy has not been independently evaluated with Alfred's microphone and room, so adjust the threshold if it misses the phrase or wakes too often.

## Privacy

Audio is captured locally for wake-word detection and transcription. Text prompts are sent to Gemini for cloud responses, and response text is sent to Edge TTS for speech synthesis. Alfred's file tools only operate within Desktop, Documents, and Downloads.
