"""Mel-spectrogram feature extraction.

The parameters here are the source of truth for both training and the on-device
firmware. Any change must be mirrored in `pico/mfcc.cpp`.
"""

from dataclasses import dataclass
import numpy as np
import librosa


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 16000
    window_s: float = 1.0
    frame_ms: int = 25
    hop_ms: int = 10
    n_mels: int = 40
    fmin: float = 125.0
    fmax: float = 7500.0
    log_offset: float = 1e-6

    @property
    def n_samples(self) -> int:
        return int(self.sample_rate * self.window_s)

    @property
    def frame_len(self) -> int:
        return int(self.sample_rate * self.frame_ms / 1000)

    @property
    def hop_len(self) -> int:
        return int(self.sample_rate * self.hop_ms / 1000)

    @property
    def n_frames(self) -> int:
        return 1 + (self.n_samples - self.frame_len) // self.hop_len


DEFAULT_CONFIG = FeatureConfig()


def log_mel_spectrogram(
    audio: np.ndarray, cfg: FeatureConfig = DEFAULT_CONFIG
) -> np.ndarray:
    """Return a [n_frames, n_mels] log-mel spectrogram in float32."""
    if audio.ndim != 1:
        raise ValueError("audio must be 1-D mono")

    if len(audio) < cfg.n_samples:
        audio = np.pad(audio, (0, cfg.n_samples - len(audio)))
    elif len(audio) > cfg.n_samples:
        audio = audio[: cfg.n_samples]

    n_fft = 1
    while n_fft < cfg.frame_len:
        n_fft <<= 1

    mel = librosa.feature.melspectrogram(
        y=audio.astype(np.float32),
        sr=cfg.sample_rate,
        n_fft=n_fft,
        hop_length=cfg.hop_len,
        win_length=cfg.frame_len,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        power=2.0,
        center=False,
    )
    log_mel = np.log(mel + cfg.log_offset).astype(np.float32)
    return log_mel.T[: cfg.n_frames]
