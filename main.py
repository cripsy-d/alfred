"""Run Alfred: local wake-word/listening with a Gemini cloud brain."""

from __future__ import annotations

import os
import sys
import argparse
from pathlib import Path

SAMPLE_RATE = 16000
CHUNK_SIZE = 1280  # OpenWakeWord expects 80 ms frames at 16 kHz.
DEFAULT_WAKE_WORD_MODEL = Path(__file__).resolve().parent / "models" / "hey_alfred.onnx"
WAKE_WORD_MODEL = os.environ.get("ALFRED_WAKE_WORD", str(DEFAULT_WAKE_WORD_MODEL))
WAKE_WORD_KEY = Path(WAKE_WORD_MODEL).stem if Path(WAKE_WORD_MODEL).suffix else WAKE_WORD_MODEL
EXIT_PHRASES = ("go to sleep", "shut down assistant", "goodbye alfred", "exit assistant")


def _load_wake_word_model():
    try:
        from openwakeword.utils import download_models
        from openwakeword.model import Model
    except ImportError as exc:
        raise RuntimeError("Wake word detection requires openwakeword. Install the project dependencies first.") from exc
    try:
        download_models()
        return Model(wakeword_models=[WAKE_WORD_MODEL], inference_framework="onnx")
    except Exception as exc:
        raise RuntimeError(
            f"Could not load wake word model '{WAKE_WORD_MODEL}'. Check the model name and internet connection: {exc}"
        ) from exc


def _wait_for_wake_word(model) -> bool:
    import numpy as np
    import sounddevice as sd

    model.reset()
    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=CHUNK_SIZE) as stream:
            while True:
                audio_chunk, overflowed = stream.read(CHUNK_SIZE)
                if overflowed:
                    print("Microphone buffer overflow while waiting for wake word.")
                audio_data = np.asarray(audio_chunk, dtype=np.int16).reshape(-1)
                prediction = model.predict(audio_data)
                if float(prediction.get(WAKE_WORD_KEY, 0.0)) > float(os.environ.get("ALFRED_WAKE_THRESHOLD", "0.7")):
                    print("Wake word detected.")
                    return True
    except KeyboardInterrupt:
        return False
    except Exception as exc:
        raise RuntimeError(f"Wake word microphone error: {exc}") from exc


def run_assistant() -> None:
    try:
        import sounddevice as sd
        from brain import ask_alfred
        from voice import record_until_silence, speak, transcribe_audio
        from speaker_verification import has_voice_profile, verify_voice
    except ImportError as exc:
        print(f"A required package is missing: {exc}", file=sys.stderr)
        raise

    if not has_voice_profile():
        print("Local voice verification is not set up. Run `py main.py --enroll-voice` once before using voice commands.")
        return

    try:
        model = _load_wake_word_model()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc

    try:
        speak("Systems online, Sir. I am at your disposal.")
    except Exception as exc:
        print(f"Voice startup unavailable: {exc}")

    try:
        while True:
            print("\n[Standby] Say 'Hey Alfred' to wake Alfred, or press Ctrl+C to exit.")
            if not _wait_for_wake_word(model):
                break
            speak("Yes, Sir?")
            try:
                audio = record_until_silence(sample_rate=SAMPLE_RATE)
                user_text = transcribe_audio(audio)
            except Exception as exc:
                print(f"Could not capture or transcribe speech: {exc}")
                speak("I’m having trouble with the microphone, Sir. I shall try again.")
                continue

            if not user_text:
                speak("I didn't quite catch that, Sir.")
                continue

            print(f"You: {user_text}")
            try:
                voice_matches, score, threshold = verify_voice(audio)
            except Exception as exc:
                print(f"Could not verify the speaker: {exc}")
                speak("I could not verify the voice, so I have ignored that command.")
                continue
            if not voice_matches:
                print(f"Voice did not match the enrolled profile (score {score:.2f}, threshold {threshold:.2f}); command ignored.")
                speak("I cannot verify that voice, so I have ignored the command.")
                continue

            if any(phrase in user_text.casefold() for phrase in EXIT_PHRASES):
                speak("Very well, Sir. I shall be here if you require anything.")
                break
            reply = ask_alfred(user_text)
            speak(reply)
    except KeyboardInterrupt:
        print("\nAlfred is shutting down.")
    finally:
        try:
            sd.stop()
        except Exception:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Alfred local voice assistant")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--enroll-voice", action="store_true", help="record five samples to create your local voice profile")
    actions.add_argument("--remove-voice-profile", action="store_true", help="delete your local voice profile")
    actions.add_argument("--voice-status", action="store_true", help="show whether a local voice profile is enrolled")
    args = parser.parse_args()

    if args.enroll_voice:
        from voice import record_until_silence
        from speaker_verification import enroll_voice
        enroll_voice(record_until_silence)
    elif args.remove_voice_profile:
        from speaker_verification import remove_voice_profile
        print("Voice profile deleted." if remove_voice_profile() else "No voice profile was found.")
    elif args.voice_status:
        from speaker_verification import voice_profile_status
        print(voice_profile_status())
    else:
        run_assistant()
