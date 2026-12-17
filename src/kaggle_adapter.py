"""
ÉTAPE 1 (suite) — Préparation des données réelles Kaggle.

Le dataset suggéré par le sujet (hiteshsom/customer-support-audio-call-dataset) a été retiré
de Kaggle. Il est remplacé par deux sources réelles, toutes deux en téléphonie 8 kHz :

1. InfoBay AI, « call center audio dual channel » (CC BY 4.0)
   Un appel = un dossier `Sample - XX/` contenant un fichier par locuteur (SPEAKER_00.wav, ...).
   Les pistes ont la même durée (alignées dans le temps) et contiennent des zéros exacts quand
   le locuteur se tait : ce sont des pistes déjà séparées par diarisation, pas des micros bruts.
   -> On reconstruit un fichier STÉRÉO : canal gauche = agent, canal droit = client.
      * pistes « parasites » (< 10 % du temps de parole total : bip, musique, SVI) ignorées ;
      * agent = la piste qui parle le plus (règle « most », voir config.ROLE_RULE) ;
      * client = somme des autres pistes retenues (le client + un éventuel tiers).

2. Axon Labs, « Call Center Speech Recognition Dataset » (CC BY-NC 4.0)
   Un appel = un .mp3 mono + un .docx (résumé, sentiment du client, transcription horodatée).
   -> conversion en .wav mono 8 kHz, extraction de la transcription (heure de début de chaque
      prise de parole) pour valider la VAD sur de vrais appels, dédoublonnage (un même audio
      est publié deux fois sous deux noms dans le dataset).

Sortie : data/raw/kaggle_prepared/{infobay,axon}/*.wav + manifest.csv
"""
from __future__ import annotations

import csv
import json
import re
import zipfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

import config as C

SR = 8000
MIN_TRACK_SHARE = 0.10      # une piste qui parle < 10 % du temps de parole total est ignorée
ACTIVE_BELOW_PEAK_DB = 25   # trame active = énergie > (95e percentile - 25 dB) et non nulle
DUPLICATE_CORR = 0.95


def _slug(text: str) -> str:
    import unicodedata
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()   # français -> francais
    text = text.strip().replace(" ", "_")
    return re.sub(r"[^A-Za-z0-9_\-]", "", text).strip("_")


def _up_to_date(dst: Path, sources) -> bool:
    """Vrai si `dst` existe et est plus récent que toutes ses sources : on ne le réécrit pas
    (sinon le cache des KPI serait invalidé à chaque `prepare`)."""
    return dst.exists() and dst.stat().st_mtime >= max(Path(s).stat().st_mtime for s in sources)


def track_speech_seconds(y: np.ndarray, sr: int = SR) -> float:
    hop = sr // 100
    fr = y[: len(y) // hop * hop].reshape(-1, hop)
    rms = np.sqrt((fr ** 2).mean(axis=1))
    nz = rms > 1e-6
    if not nz.any():
        return 0.0
    e = 20 * np.log10(rms[nz])
    return float((e > np.percentile(e, 95) - ACTIVE_BELOW_PEAK_DB).sum() * 0.01)


# --------------------------------------------------------------------------- InfoBay
def prepare_infobay(src: Path, dst: Path) -> list[dict]:
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    for sample in sorted(p for p in src.rglob("*") if p.is_dir() and list(p.glob("SPEAKER_*.wav"))):
        tracks = sorted(sample.glob("SPEAKER_*.wav"))
        ys, sr0 = [], None
        for t in tracks:
            y, sr0 = sf.read(t, dtype="float32", always_2d=False)
            if y.ndim > 1:
                y = y.mean(axis=1)
            ys.append(librosa.resample(y, orig_sr=sr0, target_sr=SR) if sr0 != SR else y)
        n = min(len(y) for y in ys)
        ys = [y[:n] for y in ys]
        speech = [track_speech_seconds(y) for y in ys]
        total = sum(speech) or 1.0
        kept = [i for i, s in enumerate(speech) if s / total >= MIN_TRACK_SHARE]
        agent = max(kept, key=lambda i: speech[i])
        others = [i for i in kept if i != agent]
        client = np.sum([ys[i] for i in others], axis=0) if others else np.zeros(n, dtype=np.float32)
        stereo = np.stack([ys[agent], client], axis=1)
        peak = np.abs(stereo).max()
        if peak > 0.99:                               # la somme de pistes peut saturer
            stereo = 0.99 * stereo / peak
        lang = _slug(sample.parent.name)
        num = re.sub(r"\D", "", sample.name) or sample.name
        name = f"infobay_{lang}_{int(num):02d}" if num.isdigit() else f"infobay_{lang}_{_slug(sample.name)}"
        if not _up_to_date(dst / f"{name}.wav", tracks):
            sf.write(dst / f"{name}.wav", stereo, SR, subtype="PCM_16")
        rows.append({
            "call": name, "source": "InfoBay", "mode": "stereo", "duration_s": round(n / SR, 1),
            "n_tracks": len(tracks),
            "tracks_speech_s": " / ".join(f"{t.stem}:{s:.0f}" for t, s in zip(tracks, speech)),
            "agent_track": tracks[agent].stem,
            "client_tracks": "+".join(tracks[i].stem for i in others),
            "ignored_tracks": "+".join(tracks[i].stem for i in range(len(tracks)) if i not in kept),
            "origin": str(sample.relative_to(src.parent)),
        })
    return rows


# --------------------------------------------------------------------------- Axon
def read_docx_paragraphs(path: Path) -> list[str]:
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf8")
    paras = [re.sub(r"<[^>]+>", "", p) for p in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S)]
    import html
    return [html.unescape(p).strip() for p in paras if p.strip()]


def parse_axon_docx(path: Path) -> dict:
    paras = read_docx_paragraphs(path)
    info = {"conversation_type": "", "sentiment": "", "utterances": []}
    for i, p in enumerate(paras):
        if p == "Conversation type" and i + 1 < len(paras):
            info["conversation_type"] = paras[i + 1]
        if p == "Customer sentiment" and i + 1 < len(paras):
            info["sentiment"] = paras[i + 1]
    ts = re.compile(r"^(\d{2}):(\d{2}):(\d{2})$")
    for i, p in enumerate(paras):
        m = ts.match(p)
        if m:
            t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            text = paras[i + 1] if i + 1 < len(paras) and not ts.match(paras[i + 1]) else ""
            info["utterances"].append({"t": t, "text": text})
    return info


def prepare_axon(src: Path, dst: Path) -> list[dict]:
    dst.mkdir(parents=True, exist_ok=True)
    rows, fingerprints = [], {}
    # Un .mp3 dont le nom ne contient pas l'identifiant de son dossier est suspect (mal rangé
    # dans le dataset) : on le traite en dernier, pour que ce soit lui qui soit écarté si doublon.
    mismatch = lambda m: m.parent.name.split(" ")[0] not in m.stem
    for mp3 in sorted(src.rglob("*.mp3"), key=lambda m: (mismatch(m), str(m))):
        folder = mp3.parent.name                                 # ex. "1735404531.458927 (EN customer support )"
        label = re.search(r"\((.*)\)", folder)
        label = _slug(label.group(1)) if label else _slug(mp3.stem)
        name = f"axon_{label}"
        out_wav = dst / f"{name}.wav"
        fresh = _up_to_date(out_wav, [mp3])
        # Déjà converti : on ne décode que 30 s (empreinte anti-doublon) au lieu de tout l'appel
        y, _ = librosa.load(mp3, sr=SR, mono=True, duration=30 if fresh else None)
        duration = sf.info(out_wav).duration if fresh else len(y) / SR
        fp = y[: 30 * SR]
        dup = next((k for k, f in fingerprints.items()
                    if len(f) == len(fp) and np.corrcoef(f, fp)[0, 1] > DUPLICATE_CORR), None)
        docx = next(iter(mp3.parent.glob("*.docx")), None)
        meta = parse_axon_docx(docx) if docx else {"conversation_type": "", "sentiment": "", "utterances": []}
        row = {"call": name, "source": "Axon", "mode": "mono", "duration_s": round(duration, 1),
               "n_tracks": 1, "conversation_type": meta["conversation_type"],
               "n_utterances": len(meta["utterances"]), "sentiment": meta["sentiment"][:200],
               "origin": str(mp3.relative_to(src.parent))}
        if dup:
            row["ignored_tracks"] = f"DOUBLON de {dup} (même audio), écarté"
            rows.append(row)
            continue
        fingerprints[name] = fp
        if not fresh:
            sf.write(out_wav, y, SR, subtype="PCM_16")
        (dst / f"{name}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        rows.append(row)
    return rows


def prepare_all(raw: Path = C.DATA_RAW / "kaggle", out: Path = C.DATA_RAW / "kaggle_prepared") -> list[dict]:
    rows = []
    if (raw / "infobay").exists():
        rows += prepare_infobay(raw / "infobay", out / "infobay")
    if (raw / "axon").exists():
        rows += prepare_axon(raw / "axon", out / "axon")
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return rows
