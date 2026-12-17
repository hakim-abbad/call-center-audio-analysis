"""
ÉTAPE 2 — EXTRACTION DE CARACTÉRISTIQUES : VAD + évolution de l'énergie.

Pour chaque canal (agent, client, ou mix en mono) :
  1. Découpage en trames de 25 ms avec un pas de 10 ms (100 trames / seconde).
  2. Énergie RMS de chaque trame, convertie en dB : E_dB = 20·log10(RMS).
  3. VAD (Voice Activity Detection) par seuil adaptatif :
        plancher de bruit  = 10e percentile de E_dB  (les trames les plus calmes)
        niveau de parole   = 95e percentile de E_dB  (les trames les plus fortes)
        seuil = max(plancher + 9 dB, niveau_parole - 25 dB)
     Le 2e terme élimine la fuite de la voix de l'autre interlocuteur (diaphonie),
     qui arrive environ 25-30 dB plus bas que la voix du canal.
  4. Règle anti-diaphonie (stéréo) : une trame n'est de la parole de l'agent que si
     l'énergie du canal agent n'est pas 15 dB plus faible que le maximum local (±150 ms)
     du canal client, et inversement. Une vraie prise de parole simultanée garde deux
     niveaux proches ; une simple fuite est 25 à 30 dB plus bas.
  4b. Filtres anti-bruit et anti-musique (ajoutés pour les appels réels) :
     - planéité spectrale > 0,30 -> bruit large bande, rejeté trame par trame ;
     - flux spectral médian < 0,25 sur un bloc de 1 s -> son tenu (musique d'attente,
       tonalité), bloc rejeté. Flux mesuré sur le log-spectre limité à 40 dB sous le pic. La parole change de spectre à chaque syllabe (flux élevé),
       un accord tenu non (flux faible).
  5. Lissage temporel du masque (post-traitement « hangover ») :
        pauses < 0,30 s fusionnées (respirations entre les mots)
        segments de parole < 0,20 s supprimés (clics, bruits brefs)
  6. Évolution de l'énergie au cours du temps :
        courbe lissée (moyenne glissante sur 1 s)
        énergie moyenne de la voix dans 10 tranches temporelles de l'appel
        pente (régression linéaire) -> l'appel monte-t-il en tension ?
  7. En mono seulement : diarisation simplifiée (qui parle ?) par MFCC + hauteur de voix (f0)
     + K-Means à 2 classes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import config as C
from preprocessing import PreprocessedCall

VAD_MAX_BELOW_PEAK_DB = 25.0
CROSSTALK_DB = 15.0   # un canal 15 dB plus faible que l'autre ne contient que de la fuite


@dataclass
class ChannelFeatures:
    energy_db: np.ndarray          # énergie par trame (dB)
    energy_smooth_db: np.ndarray   # moyenne glissante 1 s
    zcr: np.ndarray                # taux de passage par zéro (indice voisé / non voisé)
    flatness: np.ndarray           # planéité spectrale par trame (0 = tonal, 1 = bruit blanc)
    flux: np.ndarray               # flux spectral par trame (variation du spectre)
    vad: np.ndarray                # masque booléen parole / silence par trame (lissé)
    vad_raw: np.ndarray            # masque avant lissage
    threshold_db: float
    noise_floor_db: float
    segments: list                 # [(début_s, fin_s), ...]
    slice_energy_db: np.ndarray    # énergie moyenne de la voix par tranche temporelle
    energy_slope_db_per_min: float


@dataclass
class CallFeatures:
    name: str
    mode: str
    duration: float
    hop_s: float
    times: np.ndarray
    channels: dict = field(default_factory=dict)   # rôle -> ChannelFeatures
    diarization: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------
def frame_params(sr: int):
    return int(sr * C.FRAME_MS / 1000), int(sr * C.HOP_MS / 1000)


def rms_db(y: np.ndarray, sr: int) -> np.ndarray:
    n_fft, hop = frame_params(sr)
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop, center=True)[0]
    return 20 * np.log10(rms + 1e-10)


def _runs(mask: np.ndarray):
    """Découpe un masque booléen en suites (valeur, début, fin_exclue)."""
    if len(mask) == 0:
        return []
    change = np.flatnonzero(np.diff(mask.astype(np.int8))) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(mask)]
    return [(bool(mask[s]), s, e) for s, e in zip(starts, ends)]


def smooth_vad(mask: np.ndarray, hop_s: float) -> np.ndarray:
    m = mask.copy()
    min_sil = int(round(C.VAD_MIN_SILENCE_S / hop_s))
    min_sp = int(round(C.VAD_MIN_SPEECH_S / hop_s))
    for val, s, e in _runs(m):                       # 1) bouche les petites pauses
        if not val and (e - s) < min_sil and s > 0 and e < len(m):
            m[s:e] = True
    for val, s, e in _runs(m):                       # 2) retire les petits bruits
        if val and (e - s) < min_sp:
            m[s:e] = False
    return m


def mask_to_segments(mask: np.ndarray, hop_s: float):
    return [(round(s * hop_s, 2), round(e * hop_s, 2)) for v, s, e in _runs(mask) if v]


def energy_vad(energy_db: np.ndarray, hop_s: float):
    noise_floor = float(np.percentile(energy_db, 10))
    speech_level = float(np.percentile(energy_db, 95))
    threshold = max(noise_floor + C.VAD_MARGIN_DB, speech_level - VAD_MAX_BELOW_PEAK_DB)
    raw = energy_db > threshold
    return raw, threshold, noise_floor


def spectral_flatness_flux(y: np.ndarray, sr: int, n: int):
    """Planéité spectrale et flux spectral par trame (même pas de 10 ms que l'énergie)."""
    _, hop = frame_params(sr)
    S = np.abs(librosa.stft(y, n_fft=256, hop_length=hop)) + 1e-6
    flat = librosa.feature.spectral_flatness(S=S)[0]
    L = np.log(S)
    # Plancher dynamique à -40 dB sous le pic de chaque trame : sans lui, le bruit de fond logé
    # entre les harmoniques varie au hasard et fait croire à un spectre qui change (flux élevé).
    L = np.maximum(L, L.max(axis=0, keepdims=True) - np.log(100.0))
    L = L - L.mean(axis=0)                         # forme du spectre, indépendamment du volume
    flux = np.r_[0.0, np.sqrt((np.diff(L, axis=1) ** 2).mean(axis=0))]
    pad = lambda v: np.pad(v, (0, max(0, n - len(v))), mode="edge")[:n]
    return pad(flat), pad(flux)


def music_filter(vad: np.ndarray, active: np.ndarray, flux: np.ndarray, hop_s: float) -> np.ndarray:
    """Retire les blocs de 1 s dont le flux spectral médian (trames actives) est celui d'un son tenu."""
    if not C.VAD_MUSIC_FILTER:
        return vad
    m = vad.copy()
    blk = int(C.VAD_MUSIC_BLOCK_S / hop_s)
    for v, s, e in _runs(vad):
        if not v:
            continue
        starts = list(range(s, e, blk))
        if len(starts) > 1 and e - starts[-1] < blk // 2:   # petit reste rattaché au bloc précédent
            starts.pop()
        for i, a in enumerate(starts):
            b = starts[i + 1] if i + 1 < len(starts) else e
            sel = active[a:b]
            if sel.sum() >= 50 and np.median(flux[a:b][sel]) < C.VAD_FLUX_MIN:   # >= 0,5 s de son actif
                m[a:b] = False
    return m


def finalize_vad(raw: np.ndarray, flux: np.ndarray, hop_s: float) -> np.ndarray:
    """Lissage -> filtre musique -> lissage (pour supprimer les restes trop courts)."""
    return smooth_vad(music_filter(smooth_vad(raw, hop_s), raw, flux, hop_s), hop_s)


def moving_average(x: np.ndarray, win: int) -> np.ndarray:
    win = max(1, win)
    return np.convolve(x, np.ones(win) / win, mode="same")


def energy_evolution(energy_db: np.ndarray, vad: np.ndarray, hop_s: float):
    """Énergie moyenne de la VOIX (trames parlées seulement) dans chaque tranche."""
    slices = np.array_split(np.arange(len(energy_db)), C.N_TIME_SLICES)
    vals = []
    for idx in slices:
        sp = idx[vad[idx]]
        vals.append(float(np.mean(energy_db[sp])) if len(sp) > 0.5 / hop_s else np.nan)
    vals = np.array(vals)
    ok = ~np.isnan(vals)
    if ok.sum() >= 3:
        centers_min = np.array([np.mean(i) * hop_s / 60 for i in slices])
        slope = float(np.polyfit(centers_min[ok], vals[ok], 1)[0])
    else:
        slope = 0.0
    return vals, slope


def channel_features(y_energy: np.ndarray, sr: int) -> ChannelFeatures:
    _, hop = frame_params(sr)
    hop_s = hop / sr
    e_db = rms_db(y_energy, sr)
    raw, thr, floor = energy_vad(e_db, hop_s)
    flat, flux = spectral_flatness_flux(y_energy, sr, len(e_db))
    raw = raw & (flat < C.VAD_FLATNESS_MAX)              # le bruit large bande n'est pas de la voix
    vad = finalize_vad(raw, flux, hop_s)
    n_fft, _ = frame_params(sr)
    zcr = librosa.feature.zero_crossing_rate(y_energy, frame_length=n_fft, hop_length=hop)[0][: len(e_db)]
    slices, slope = energy_evolution(e_db, vad, hop_s)
    return ChannelFeatures(
        energy_db=e_db,
        energy_smooth_db=moving_average(e_db, int(C.ENERGY_SMOOTH_S / hop_s)),
        zcr=zcr, flatness=flat, flux=flux, vad=vad, vad_raw=raw, threshold_db=thr, noise_floor_db=floor,
        segments=mask_to_segments(vad, hop_s),
        slice_energy_db=slices, energy_slope_db_per_min=slope,
    )


# ----------------------------------------------------------------------------------
def diarize_mono(y_pre: np.ndarray, vad: np.ndarray, sr: int, win_s: float = 0.5):
    """Sépare la parole du mix en 2 locuteurs (MFCC moyens par fenêtre + K-Means).

    Qui est l'agent ? Selon config.ROLE_RULE : le locuteur qui parle le plus ("most") ou
    celui qui parle en premier ("first", valable pour un appel entrant).
    Limite : impossible de détecter les chevauchements de parole en mono.
    """
    n_fft, hop = frame_params(sr)
    mfcc = librosa.feature.mfcc(y=y_pre, sr=sr, n_mfcc=C.N_MFCC, n_fft=512,
                                win_length=n_fft, hop_length=hop)[:, : len(vad)]
    # Hauteur de la voix (f0) par l'algorithme YIN : l'indice le plus discriminant entre
    # deux locuteurs (ex. voix grave ~120 Hz vs voix aiguë ~210 Hz)
    f0 = librosa.yin(y_pre, fmin=60, fmax=400, sr=sr, frame_length=1024, hop_length=hop)[: len(vad)]
    win = int(win_s * sr / hop)
    windows, feats = [], []
    for v, s, e in _runs(vad):
        if not v:
            continue
        for a in range(s, e, win):
            b = min(a + win, e)
            if b - a < win // 2 and windows and windows[-1][1] == a:
                windows[-1] = (windows[-1][0], b)       # rattache le petit reste
                continue
            windows.append((a, b))
    for a, b in windows:
        block = mfcc[1:, a:b]                            # on ignore c0 (= énergie)
        pitch = np.log(np.median(f0[a:b]))
        feats.append(np.r_[block.mean(axis=1), pitch])
    labels = np.full(len(vad), -1)
    if len(windows) < 4:
        labels[vad] = 0
        return labels, {"agent_label": 0, "n_windows": len(windows)}
    X = StandardScaler().fit_transform(np.array(feats))
    X[:, -1] *= np.sqrt(X.shape[1] - 1)                  # même poids : bloc MFCC (12 dims) = f0 (1 dim)
    km = KMeans(n_clusters=2, n_init=10, random_state=C.RANDOM_STATE).fit(X)
    for (a, b), lab in zip(windows, km.labels_):
        labels[a:b] = lab
    if C.ROLE_RULE == "first":
        agent_label = int(km.labels_[0])                 # le premier qui parle = l'agent
    else:
        talk = [sum(b - a for (a, b), l in zip(windows, km.labels_) if l == k) for k in (0, 1)]
        agent_label = int(np.argmax(talk))               # celui qui parle le plus = l'agent
    return labels, {"agent_label": agent_label, "n_windows": len(windows)}


def extract_features(call: PreprocessedCall) -> CallFeatures:
    sr = call.sr
    _, hop = frame_params(sr)
    hop_s = hop / sr
    feats = {role: channel_features(call.raw_channels[role], sr) for role in call.raw_channels}
    n = min(len(f.energy_db) for f in feats.values())
    for f in feats.values():                             # même nombre de trames partout
        for attr in ("energy_db", "energy_smooth_db", "zcr", "flatness", "flux", "vad", "vad_raw"):
            setattr(f, attr, getattr(f, attr)[:n])
    if call.mode == "stereo":                            # règle anti-diaphonie
        a, c = feats["agent"], feats["client"]
        win = int(0.3 / hop_s) | 1                       # max local de l'autre canal sur ±150 ms
        peaks = {id(a): maximum_filter1d(a.energy_db, win), id(c): maximum_filter1d(c.energy_db, win)}
        for me, other in ((a, c), (c, a)):
            ok = me.energy_db > peaks[id(other)] - CROSSTALK_DB
            me.vad = finalize_vad(me.vad_raw & ok, me.flux, hop_s)
            me.segments = mask_to_segments(me.vad, hop_s)
            me.slice_energy_db, me.energy_slope_db_per_min = energy_evolution(me.energy_db, me.vad, hop_s)
    cf = CallFeatures(name=call.name, mode=call.mode, duration=call.duration, hop_s=hop_s,
                      times=np.arange(n) * hop_s, channels=feats)

    if "mix" in feats:                                   # mono : on reconstruit agent/client
        mix = feats["mix"]
        labels, info = diarize_mono(call.channels["mix"], mix.vad, sr)
        cf.diarization = info
        for role, is_agent in (("agent", True), ("client", False)):
            sel = (labels == info["agent_label"]) if is_agent else (labels >= 0) & (labels != info["agent_label"])
            sel = smooth_vad(sel & mix.vad, hop_s)
            slices, slope = energy_evolution(mix.energy_db, sel, hop_s)
            cf.channels[role] = ChannelFeatures(
                energy_db=np.where(sel, mix.energy_db, mix.noise_floor_db),
                energy_smooth_db=mix.energy_smooth_db, zcr=mix.zcr, flatness=mix.flatness, flux=mix.flux,
                vad=sel, vad_raw=sel,
                threshold_db=mix.threshold_db, noise_floor_db=mix.noise_floor_db,
                segments=mask_to_segments(sel, hop_s),
                slice_energy_db=slices, energy_slope_db_per_min=slope)
    return cf
