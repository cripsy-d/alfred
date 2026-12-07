"""Local microphone, speech recognition, and speech output."""

from __future__ import annotations

import asyncio
import os
import tempfile
from functools import lru_cache

import numpy as np

VOICE = os.environ.get("ALFRED_VOICE", "en-GB-RyanNeural")


@lru_cache(maxsize=1)
def _whisper_model():
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("Local transcription requires faster-whisper. Install the project dependencies first.") from exc
    model_name = os.environ.get("ALFRED_WHISPER_MODEL", "tiny.en")
    return WhisperModel(model_name, device="cpu", compute_type="int8")


def record_until_silence(
    sample_rate: int = 16000,
    silence_threshold: float = 0.015,
    silence_duration: float = 1.2,
    max_duration: float = 12,
) -> np.ndarray:
    """Record mono float audio until speech pauses or the time limit is reached."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Microphone capture requires sounddevice.") from exc

    print("Listening...")
    chunk_samples = int(sample_rate * 0.1)
    silent_chunks = 0
    max_silent_chunks = max(1, int(silence_duration / 0.1))
    max_chunks = max(1, int(max_duration / 0.1))
    chunks: list[np.ndarray] = []
    speech_started = False
    try:
        with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", blocksize=chunk_samples) as stream:
            for _ in range(max_chunks):
                audio_chunk, overflowed = stream.read(chunk_samples)
                if overflowed:
                    print("Microphone buffer overflow; continuing.")
                chunk = np.asarray(audio_chunk, dtype=np.float32).reshape(-1).copy()
                chunks.append(chunk)
                volume = float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size else 0.0
                if volume >= silence_threshold:
                    speech_started = True
                    silent_chunks = 0
                elif speech_started:
                    silent_chunks += 1
                    if silent_chunks >= max_silent_chunks:
                        break
    except Exception as exc:
        raise RuntimeError(f"Could not record from the microphone: {exc}") from exc
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def transcribe_audio(audio_data: np.ndarray) -> str:
    """Transcribe audio locally using faster-whisper on CPU."""
    if audio_data.size == 0:
        return ""
    segments, _ = _whisper_model().transcribe(audio_data.astype(np.float32, copy=False), beam_size=1, vad_filter=True)
    return " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()


async def _generate_tts(text: str, output_path: str) -> None:
    try:
        import edge_tts
    except ImportError as exc:
        raise RuntimeError("Speech output requires edge-tts.") from exc
    communicate = edge_tts.Communicate(text, VOICE, rate="-3%", pitch="-2Hz")
    await communicate.save(output_path)


def _play_audio(path: str) -> None:
    # pygame can play Edge TTS MP3 output directly without ffmpeg/pydub.
    import pygame

    pygame.mixer.init()
    try:
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(20)
    finally:
        pygame.mixer.quit()


def speak(text: str) -> None:
    """Generate cloud TTS and play it, with a clean text fallback on failure."""
    text = (text or "").strip()
    if not text:
        return
    print(f"Alfred: {text}")
    fd, tmp_path = tempfile.mkstemp(suffix=".mp3", prefix="alfred-")
    os.close(fd)
    try:
        try:
            asyncio.run(_generate_tts(text, tmp_path))
        except RuntimeError as exc:
            # Support callers already running in an asyncio event loop.
            if "asyncio.run() cannot be called" not in str(exc):
                raise
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(_generate_tts(text, tmp_path))
            finally:
                loop.close()
        _play_audio(tmp_path)
    except Exception as exc:
        print(f"Speech playback unavailable: {exc}")
    finally:
        try:
            os.remove(tmp_path)
        except FileNotFoundError:
            pass
