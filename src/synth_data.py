"""
Générateur d'appels synthétiques (agent / client) avec vérité terrain.

Pourquoi ? Le dataset Kaggle n'a pas d'annotation « qui parle quand ». Pour mesurer
objectivement la qualité de notre détection d'activité vocale (VAD), on fabrique des
appels dont on connaît exactement les tours de parole, puis on compare.

Le signal imite la parole :
  - une suite de « syllabes » voisées de 120 à 300 ms (fréquence fondamentale f0
    avec micro-variations, harmoniques pondérées par des formants de voyelles) ;
  - de courtes coupures entre syllabes et des respirations ;
  - un bruit de fond (ligne téléphonique) et une fuite d'un canal dans l'autre.

Quatre scénarios de dynamique d'appel sont générés :
  normal          : échange équilibré
  escalade        : client de plus en plus fort, longues prises de parole, interruptions
  silences        : longues attentes (« dead air ») pendant que l'agent cherche
  monologue_agent : l'agent parle presque tout le temps
  attente_musicale (ajouté ensuite) : comme « silences », mais les attentes sont remplies par
                    une musique d'attente sur le canal agent, avec un grésillement de ligne
                    côté client. Musique et bruit ne sont PAS de la parole dans la vérité terrain.
"""
from __future__ import annotations

import json
import numpy as np
import soundfile as sf

from config import DATA_RAW, TARGET_SR

SR = TARGET_SR
VOWEL_FORMANTS = [(730, 1090, 2440), (270, 2290, 3010), (300, 870, 2240),
                  (530, 1840, 2480), (570, 840, 2410)]


def _syllable(rng, dur, f0, gain):
    n = int(dur * SR)
    t = np.arange(n) / SR
    # contour de f0 : légère pente + vibrato aléatoire (jitter)
    f0_t = f0 * (1 + 0.08 * rng.uniform(-1, 1) * t / max(dur, 1e-3)
                 + 0.02 * np.sin(2 * np.pi * rng.uniform(3, 7) * t))
    phase = 2 * np.pi * np.cumsum(f0_t) / SR
    formants = VOWEL_FORMANTS[rng.integers(len(VOWEL_FORMANTS))]
    sig = np.zeros(n)
    for k in range(1, int(3800 // f0) + 1):
        fk = k * f0
        amp = sum(np.exp(-((fk - F) / 180.0) ** 2) for F in formants) + 0.05
        sig += amp / k ** 0.6 * np.sin(k * phase)
    sig += 0.05 * rng.standard_normal(n)              # souffle / consonnes
    env = np.hanning(n) ** 0.5
    sig *= env
    return gain * sig / (np.max(np.abs(sig)) + 1e-9)


def _turn(rng, dur, f0, gain):
    """Un tour de parole = syllabes + micro-pauses (< 0.3 s, donc toujours de la parole)."""
    out, total = [], 0.0
    while total < dur:
        s = rng.uniform(0.12, 0.30)
        out.append(_syllable(rng, s, f0 * rng.uniform(0.92, 1.08), gain * rng.uniform(0.7, 1.0)))
        gap = rng.uniform(0.02, 0.08) if rng.random() > 0.12 else rng.uniform(0.12, 0.25)
        out.append(np.zeros(int(gap * SR)))
        total += s + gap
    x = np.concatenate(out)
    return x[: int(dur * SR)]


def _schedule(rng, scenario, duration):
    """Renvoie la liste des tours (locuteur, début, fin, gain)."""
    turns, t, speaker = [], 0.3, "agent"
    while t < duration - 2:
        progress = t / duration
        if scenario == "normal":
            d = rng.uniform(2, 6) if speaker == "agent" else rng.uniform(1.5, 5)
            gap = rng.uniform(0.3, 1.2)
        elif scenario == "escalade":
            d = rng.uniform(2, 4) if speaker == "agent" else rng.uniform(3, 9)
            gap = rng.uniform(-1.0, -0.3) if (speaker == "agent" and rng.random() < 0.45) \
                else rng.uniform(0.2, 0.8)
        elif scenario == "silences":
            d = rng.uniform(2, 5)
            gap = rng.uniform(4, 10) if rng.random() < 0.3 else rng.uniform(0.4, 1.5)
        else:  # monologue_agent
            d = rng.uniform(6, 14) if speaker == "agent" else rng.uniform(0.6, 1.8)
            gap = rng.uniform(0.3, 1.0)
        d = min(d, duration - t - 0.5)
        if d < 0.5:
            break
        if speaker == "client" and scenario == "escalade":
            gain = 0.25 + 0.6 * progress          # le client monte en volume
        else:
            gain = rng.uniform(0.35, 0.5)
        turns.append((speaker, t, t + d, gain))
        t = max(t + d + gap, t + 0.5)
        speaker = "client" if speaker == "agent" else "agent"
    return turns


def generate_call(rng, scenario, duration=90.0, stereo=True):
    n = int(duration * SR)
    chans = {"agent": np.zeros(n), "client": np.zeros(n)}
    f0 = {"agent": rng.uniform(105, 140), "client": rng.uniform(185, 230)}
    turns = _schedule(rng, scenario, duration)
    for spk, s, e, g in turns:
        seg = _turn(rng, e - s, f0[spk], g)
        i = int(s * SR)
        chans[spk][i:i + len(seg)] += seg[: n - i]
    noise = lambda lvl: lvl * rng.standard_normal(n)
    agent = chans["agent"] + 0.04 * chans["client"] + noise(0.002)   # fuite du client ~ -28 dB
    client = chans["client"] + 0.04 * chans["agent"] + noise(0.004)  # ligne client plus bruitée
    truth = {
        "scenario": scenario, "duration": duration, "stereo": stereo,
        "turns": [{"speaker": spk, "start": round(s, 3), "end": round(e, 3)} for spk, s, e, _ in turns],
    }
    if stereo:
        audio = np.stack([agent, client], axis=1)
    else:
        audio = chans["agent"] + chans["client"] + noise(0.003)
    audio = 0.9 * audio / np.max(np.abs(audio))
    return audio, truth


def hold_music(rng, dur, gain=0.35):
    """Musique d'attente : accords tenus (3 notes x 5 harmoniques) enchaînés sans silence."""
    n = int(dur * SR)
    out, t = np.zeros(n), 0
    roots = [220.0, 246.9, 261.6, 293.7, 329.6, 349.2, 392.0]
    while t < n:
        d = min(int(rng.uniform(0.5, 1.2) * SR), n - t)
        tt = np.arange(d) / SR
        f = rng.choice(roots)
        chord = sum(sum((0.6 ** k) * np.sin(2 * np.pi * f * r * (k + 1) * tt) for k in range(5))
                    for r in (1.0, 1.26, 1.5))
        env = np.clip(np.minimum(tt / 0.03, (d / SR - tt) / 0.08), 0, 1) * np.exp(-0.4 * tt)
        out[t:t + d] += chord * env
        t += d
    return gain * out / (np.max(np.abs(out)) + 1e-9)


def generate_music_call(rng, duration=90.0):
    """Appel avec mises en attente musicales : 2 ou 3 attentes de 6 à 12 s."""
    n = int(duration * SR)
    chans = {"agent": np.zeros(n), "client": np.zeros(n)}
    f0 = {"agent": rng.uniform(105, 140), "client": rng.uniform(185, 230)}
    turns, music, noise_iv = [], [], []
    t, speaker, n_holds = 0.3, "agent", 0
    while t < duration - 2:
        d = min(rng.uniform(2, 5), duration - t - 0.5)
        if d < 0.5:
            break
        turns.append((speaker, t, t + d))
        seg = _turn(rng, d, f0[speaker], rng.uniform(0.35, 0.5))
        i = int(t * SR)
        chans[speaker][i:i + len(seg)] += seg[: n - i]
        t += d
        if speaker == "agent" and n_holds < 3 and rng.random() < 0.35 and t < duration - 20:
            hold = rng.uniform(6, 12)                     # « Je vous mets en attente... »
            a, b = t + 0.4, t + 0.4 + hold
            m = hold_music(rng, hold)
            chans["agent"][int(a * SR): int(a * SR) + len(m)] += m
            music.append((round(a, 3), round(b, 3)))
            n_holds += 1
            t = b + 0.4
        else:
            t += rng.uniform(0.3, 1.2)
        speaker = "client" if speaker == "agent" else "agent"
    nb = rng.uniform(1.0, 2.0)                            # grésillement de ligne côté client
    nb_start = rng.uniform(5, duration - 5)
    burst = 0.15 * rng.standard_normal(int(nb * SR)) * np.hanning(int(nb * SR)) ** 0.2
    j = int(nb_start * SR)
    chans["client"][j:j + len(burst)] += burst[: n - j]
    noise_iv.append((round(nb_start, 3), round(nb_start + nb, 3)))
    agent = chans["agent"] + 0.04 * chans["client"] + 0.002 * rng.standard_normal(n)
    client = chans["client"] + 0.04 * chans["agent"] + 0.004 * rng.standard_normal(n)
    audio = np.stack([agent, client], axis=1)
    audio = 0.9 * audio / np.max(np.abs(audio))
    truth = {"scenario": "attente_musicale", "duration": duration, "stereo": True,
             "turns": [{"speaker": s_, "start": round(a_, 3), "end": round(b_, 3)} for s_, a_, b_ in turns],
             "music": music, "noise": noise_iv}
    return audio, truth


def main_music(n_calls=6, seed=11, first_index=25):
    rng = np.random.default_rng(seed)
    out_dir = DATA_RAW / "synthetic"
    gt_dir = out_dir / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)
    for k in range(n_calls):
        audio, truth = generate_music_call(rng, duration=float(rng.uniform(70, 120)))
        name = f"synth_{first_index + k:02d}_attente_musicale"
        sf.write(out_dir / f"{name}.wav", audio, SR)
        (gt_dir / f"{name}.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    print(f"{n_calls} appels « attente musicale » générés dans {out_dir}")


def main(n_per_scenario=6, n_mono=4, seed=7):
    rng = np.random.default_rng(seed)
    out_dir = DATA_RAW / "synthetic"
    gt_dir = out_dir / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)
    scenarios = ["normal", "escalade", "silences", "monologue_agent"]
    idx = 0
    for sc in scenarios:
        for _ in range(n_per_scenario):
            idx += 1
            audio, truth = generate_call(rng, sc, duration=float(rng.uniform(60, 120)))
            name = f"synth_{idx:02d}_{sc}"
            sf.write(out_dir / f"{name}.wav", audio, SR)
            (gt_dir / f"{name}.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    for j in range(n_mono):
        sc = scenarios[j % len(scenarios)]
        audio, truth = generate_call(rng, sc, duration=90.0, stereo=False)
        name = f"synth_mono_{j + 1:02d}_{sc}"
        sf.write(out_dir / f"{name}.wav", audio, SR)
        (gt_dir / f"{name}.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    print(f"{idx} appels stéréo + {n_mono} appels mono générés dans {out_dir}")


if __name__ == "__main__":
    main()
