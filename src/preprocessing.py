"""
ÉTAPE 1 — PRÉTRAITEMENT : démultiplexage des canaux (Agent vs Client).

Dans un centre d'appels, l'enregistrement est souvent en stéréo : un canal par
interlocuteur. Séparer les canaux permet d'analyser chaque personne de façon isolée
(qui parle, combien, avec quelle énergie).

Chaîne de traitement d'un fichier :
  1. Chargement en conservant les canaux (mono=False) et la fréquence d'origine.
  2. Diagnostic : vrai stéréo, « faux stéréo » (deux canaux identiques) ou mono.
  3. Rééchantillonnage à 16 kHz (suffisant pour la parole, 3x moins de calcul qu'à 48 kHz).
  4. Nettoyage de chaque canal : retrait de la composante continue (DC),
     filtre passe-haut 80 Hz (ronflement), normalisation avec un gain commun
     aux deux canaux, pré-accentuation (copie séparée, pour les MFCC).
  5. Sauvegarde des canaux séparés dans data/processed/.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

import config as C


@dataclass
class PreprocessedCall:
    name: str
    sr: int
    duration: float
    mode: str                       # "stereo", "fake_stereo" ou "mono"
    channels: dict = field(default_factory=dict)   # {"agent": y, "client": y} ou {"mix": y}
    raw_channels: dict = field(default_factory=dict)  # même chose sans pré-accentuation (pour l'énergie)
    info: dict = field(default_factory=dict)


def highpass(y: np.ndarray, sr: int, cutoff: float = C.HIGHPASS_CUTOFF_HZ) -> np.ndarray:
    """Filtre de Butterworth d'ordre 4, appliqué aller-retour (pas de déphasage)."""
    sos = butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y)


def clean_channel(y: np.ndarray, sr: int, peak: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Renvoie (signal nettoyé pour l'énergie, signal pré-accentué pour les MFCC).

    `peak` : gain de normalisation COMMUN aux deux canaux en stéréo. On ne normalise pas
    chaque canal séparément, sinon on perdrait le rapport de niveau agent/client dont
    l'étape 2 a besoin pour reconnaître la diaphonie (fuite d'un canal dans l'autre).
    """
    y = y - np.mean(y)                       # composante continue
    y = highpass(y, sr)
    peak = peak if peak is not None else np.max(np.abs(y)) + 1e-9
    y = 0.95 * y / peak                      # normalisation crête
    y_pre = librosa.effects.preemphasis(y, coef=C.PREEMPHASIS)
    return y.astype(np.float32), y_pre.astype(np.float32)


def diagnose_channels(y: np.ndarray) -> tuple[str, float]:
    """Détermine si le fichier est vraiment stéréo (canaux différents)."""
    if y.ndim == 1 or y.shape[0] == 1:
        return "mono", 1.0
    a, b = y[0], y[1]
    if np.std(a) < 1e-6 or np.std(b) < 1e-6:
        return "fake_stereo", 1.0
    corr = float(np.corrcoef(a, b)[0, 1])
    return ("fake_stereo" if corr > C.FAKE_STEREO_CORR else "stereo"), corr


def preprocess_file(path: Path, save: bool = True) -> PreprocessedCall:
    y, sr0 = librosa.load(path, sr=None, mono=False)
    mode, corr = diagnose_channels(y)
    if y.ndim == 1:
        y = y[np.newaxis, :]
    y = librosa.resample(y, orig_sr=sr0, target_sr=C.TARGET_SR) if sr0 != C.TARGET_SR else y
    sr = C.TARGET_SR

    call = PreprocessedCall(name=path.stem, sr=sr, duration=y.shape[-1] / sr, mode=mode,
                            info={"orig_sr": int(sr0), "n_channels": int(y.shape[0]),
                                  "channel_correlation": round(corr, 4)})
    if mode == "stereo":
        sources = {"agent": y[C.AGENT_CHANNEL], "client": y[C.CLIENT_CHANNEL]}
    else:  # mono ou faux stéréo -> un seul signal mélangé
        sources = {"mix": np.mean(y, axis=0)}

    common_peak = max(np.max(np.abs(highpass(sig - np.mean(sig), sr))) for sig in sources.values()) + 1e-9
    for role, sig in sources.items():
        clean, pre = clean_channel(sig, sr, peak=common_peak)
        call.raw_channels[role] = clean
        call.channels[role] = pre
        if save:
            out = C.DATA_PROCESSED / call.name
            out.mkdir(parents=True, exist_ok=True)
            sf.write(out / f"{role}.wav", clean, sr)
    return call


def list_audio_files(folder: Path = C.DATA_RAW) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in C.AUDIO_EXTENSIONS)
