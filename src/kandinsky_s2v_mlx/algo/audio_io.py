"""Speech-track loading, silence padding, chunk planning, and feature splitting."""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import numpy as np

AUDIO_SAMPLE_RATE = 16000
TEMPORAL_COMPRESSION_RATIO = 4


def audio_duration(path: str | Path) -> float:
    import soundfile as sf

    info = sf.info(str(path))
    return float(info.frames / info.samplerate)


def chunk_duration_sec(
    latent_frames: int, fps: int = 25, temporal_compression_ratio: int = TEMPORAL_COMPRESSION_RATIO
) -> float:
    return ((latent_frames - 1) * temporal_compression_ratio + 1) / fps


def num_chunks_for(audio_seconds: float, chunk_seconds: float) -> int:
    return max(1, math.ceil(audio_seconds / chunk_seconds))


def load_speech_16k_padded(path: str | Path, target_seconds: float) -> np.ndarray:
    """Load mono 16 kHz float32 waveform padded with silence to ``target_seconds``.

    Matches upstream ``pad_with_silence`` + ``librosa.load(..., sr=16000, duration=target_seconds)``.
    """
    import librosa
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    orig_sec = data.shape[0] / sr
    if target_seconds > orig_sec + 0.01:
        pad_samples = int((target_seconds - orig_sec) * sr)
        data = np.concatenate([data, np.zeros((pad_samples, data.shape[1]), dtype=np.float32)], axis=0)
    data = data[: int(round(target_seconds * sr))]
    mono = data.mean(axis=1)
    if sr != AUDIO_SAMPLE_RATE:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=AUDIO_SAMPLE_RATE, res_type="soxr_hq")
    return mono.astype(np.float32, copy=False)


def read_original_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Mono float32 waveform + original sample rate for video muxing."""
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data.mean(axis=1), int(sr)


def split_audio_embeds(audio_embeds: mx.array, chunks: int) -> list[mx.array]:
    """Split ``(S_audio, D)`` evenly over ``chunks``, dropping the ragged tail."""
    if chunks < 1:
        raise ValueError(f"chunks must be >= 1, got {chunks}")
    usable = (audio_embeds.shape[0] // chunks) * chunks
    if usable == 0:
        raise ValueError(f"{audio_embeds.shape[0]} audio tokens cannot be split into {chunks} chunks")
    per_chunk = usable // chunks
    return [audio_embeds[i * per_chunk : (i + 1) * per_chunk] for i in range(chunks)]
