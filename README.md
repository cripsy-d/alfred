# Alfred

Alfred is a Windows desktop voice assistant with local wake-word detection and speech recognition, Gemini for cloud responses and tool selection, and spoken replies through Edge TTS.

## Features

- Wake-word detection with OpenWakeWord.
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

On first launch, OpenWakeWord may download its pre-trained models. Alfred needs a working microphone and speaker. Gemini and Edge TTS need an internet connection; microphone capture and transcription run locally.

Say “Hey Jarvis” to wake Alfred. Say “goodbye Alfred” or press Ctrl+C to exit.

## Configuration

Optional environment variables:

- `GEMINI_MODEL` changes the Gemini model (default: `gemini-3.5-flash-lite`).
- `ALFRED_VOICE` changes the Edge TTS voice (default: `en-GB-RyanNeural`).
- `ALFRED_WHISPER_MODEL` changes the local Whisper model (default: `tiny.en`).
- `ALFRED_WAKE_WORD` changes the OpenWakeWord model (default: `hey_jarvis`).
- `ALFRED_WAKE_THRESHOLD` changes wake sensitivity (default: `0.5`).

## Privacy

Audio is captured locally for wake-word detection and transcription. Text prompts are sent to Gemini for cloud responses, and response text is sent to Edge TTS for speech synthesis. Alfred's file tools only operate within Desktop, Documents, and Downloads.
