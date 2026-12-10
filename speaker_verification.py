"""Local speaker verification for Alfred's spoken commands."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
MODEL_URL = (
    "https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus/resolve/"
    "acf623ad8ca746e50baa432255cf8fc57c669c45/voxceleb_CAM%2B%2B.onnx"
)
MODEL_SHA256 = "b50810498b5bcf5773d086f6993d344476bd0c88b566a41e8d801aaf8461efad"
MODEL_SIZE = 29_292_449
PROFILE_VERSION = 1


def _data_directory() -> Path:
    root = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(root) / "Alfred"


def profile_path() -> Path:
    return _data_directory() / "voice_profile.json"


def model_path() -> Path:
    return _data_directory() / "models" / "speaker_verifier.onnx"


def has_voice_profile() -> bool:
    return profile_path().is_file()


def voice_profile_status() -> str:
    path = profile_path()
    if not path.is_file():
        return "No voice profile is enrolled."
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
        return f"Voice profile is enrolled (threshold {float(profile['threshold']):.2f})."
    except (OSError, ValueError, KeyError, TypeError):
        return "The saved voice profile is invalid. Enroll your voice again."


def remove_voice_profile() -> bool:
    path = profile_path()
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


def _ensure_model() -> Path:
    path = model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest == MODEL_SHA256:
            return path
        path.unlink()

    fd, temporary_name = tempfile.mkstemp(prefix="speaker-model-", suffix=".part", dir=path.parent)
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        digest = hashlib.sha256()
        received = 0
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "AlfredVoiceAssistant/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, temporary_path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                received += len(chunk)
                if received > MODEL_SIZE:
                    raise RuntimeError("The speaker model download was larger than expected.")
                digest.update(chunk)
                output.write(chunk)
        if received != MODEL_SIZE or digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError("The speaker model download failed its size or SHA-256 check.")
        temporary_path.replace(path)
        return path
    finally:
        temporary_path.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def _speaker_session():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(_ensure_model()), sess_options=options, providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if not inputs or not outputs or inputs[0].name != "feats":
        raise RuntimeError("The downloaded speaker model has an unexpected input format.")
    return session, inputs[0].name, outputs[0].name


def speaker_embedding(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Extract a normalized, local CAM++ speaker embedding from mono float audio."""
    if sample_rate != SAMPLE_RATE:
        raise ValueError("Speaker verification expects 16 kHz audio.")
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    if samples.size < int(0.4 * SAMPLE_RATE):
        samples = np.pad(samples, (0, int(0.4 * SAMPLE_RATE) - samples.size))
    if not np.isfinite(samples).all() or float(np.sqrt(np.mean(np.square(samples)))) < 0.003:
        raise ValueError("The recording is too quiet or invalid for speaker verification.")

    try:
        import kaldi_native_fbank as knf
    except ImportError as exc:
        raise RuntimeError("Speaker verification requires kaldi-native-fbank. Install requirements.txt.") from exc

    options = knf.FbankOptions()
    options.frame_opts.dither = 0.0
    options.mel_opts.num_bins = 80
    fbank = knf.OnlineFbank(options)
    fbank.accept_waveform(sample_rate, (np.clip(samples, -1.0, 1.0) * 32768.0).tolist())
    if fbank.num_frames_ready <= 0:
        raise ValueError("The recording did not contain enough speech for speaker verification.")
    features = np.stack([fbank.get_frame(index) for index in range(fbank.num_frames_ready)]).astype(np.float32)
    features -= features.mean(axis=0, keepdims=True)

    session, input_name, output_name = _speaker_session()
    result = session.run([output_name], {input_name: features[None, :, :]})[0][0].astype(np.float32)
    norm = float(np.linalg.norm(result))
    if not np.isfinite(norm) or norm <= 1e-8:
        raise ValueError("Could not create a reliable speaker embedding from that recording.")
    return result / norm


def _save_profile(embeddings: list[np.ndarray]) -> float:
    matrix = np.stack(embeddings)
    centroid = matrix.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
    similarities = [float(np.dot(matrix[i], matrix[j])) for i in range(len(matrix)) for j in range(i + 1, len(matrix))]
    threshold = float(np.clip(np.quantile(similarities, 0.1) - 0.05, 0.50, 0.80))
    profile = {
        "version": PROFILE_VERSION,
        "model": "WeSpeaker CAM++ VoxCeleb ONNX",
        "threshold": threshold,
        "embedding": centroid.tolist(),
    }
    path = profile_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix="voice-profile-", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        temporary_path.write_text(json.dumps(profile), encoding="utf-8")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return threshold


def enroll_voice(record_audio) -> None:
    """Enroll this user's voice from five locally recorded samples."""
    prompts = (
        "Hey Alfred. I am setting up my voice profile. Please learn how I speak.",
        "I would like Alfred to recognize my voice before carrying out my commands.",
        "This is my normal speaking voice, at my usual pace and volume.",
        "Alfred, listen carefully. I am the person who is enrolling this voice profile.",
        "When I ask Alfred to do something, it should understand my spoken command.",
    )
    embeddings: list[np.ndarray] = []
    print("Voice enrollment stays on this computer. Read each sentence naturally after its prompt.")
    print("The raw recordings are used in memory and discarded; Alfred saves only a speaker embedding.")
    for index, prompt in enumerate(prompts, start=1):
        while True:
            input(f"\nSample {index} of {len(prompts)} — press Enter when ready.")
            print(f'Say: "{prompt}"')
            audio = record_audio(sample_rate=SAMPLE_RATE, silence_threshold=0.01, silence_duration=1.0, max_duration=10)
            if audio.size < int(1.0 * SAMPLE_RATE):
                print("That sample was too short. Please try again.")
                continue
            try:
                embeddings.append(speaker_embedding(audio))
                break
            except (ValueError, RuntimeError) as exc:
                print(f"Could not use that sample: {exc}")
    threshold = _save_profile(embeddings)
    print(f"Voice profile saved locally. Match threshold: {threshold:.2f}.")


def verify_voice(audio: np.ndarray) -> tuple[bool, float, float]:
    """Return whether the audio matches the enrolled local speaker profile."""
    path = profile_path()
    if not path.is_file():
        raise RuntimeError("No voice profile is enrolled. Run `py main.py --enroll-voice` first.")
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
        if profile.get("version") != PROFILE_VERSION or not isinstance(profile.get("embedding"), list):
            raise ValueError("Unsupported voice profile format.")
        known = np.asarray(profile["embedding"], dtype=np.float32)
        threshold_override = os.environ.get("ALFRED_SPEAKER_THRESHOLD", "").strip()
        threshold = float(threshold_override) if threshold_override else float(profile["threshold"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("The saved voice profile is invalid. Run `py main.py --enroll-voice` again.") from exc
    if not 0.0 <= threshold <= 1.0 or known.ndim != 1 or known.size == 0:
        raise RuntimeError("The voice profile or threshold is invalid. Enroll your voice again.")
    current = speaker_embedding(audio)
    if current.shape != known.shape:
        raise RuntimeError("The voice model changed. Enroll your voice again.")
    score = float(np.dot(current, known) / max(float(np.linalg.norm(known)), 1e-8))
    return score >= threshold, score, threshold
