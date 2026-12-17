"""
Évaluation objective sur les appels synthétiques (dont la vérité terrain est connue).

1. VAD : comparaison trame par trame (toutes les 10 ms) entre notre masque parole/silence
   et la vérité terrain -> précision, rappel, F1. Comparaison avec une méthode de base :
   librosa.effects.split (seuil fixe à 30 dB sous le maximum).
2. Diarisation mono : % de trames de parole attribuées au bon locuteur.
3. Dynamiques d'appel : les groupes K-Means retrouvent-ils les scénarios ? (indice de Rand ajusté)
"""
from __future__ import annotations

import json

import librosa
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, f1_score, precision_score, recall_score

import config as C
from features import extract_features, frame_params
from preprocessing import list_audio_files, preprocess_file

GT_DIR = C.DATA_RAW / "synthetic" / "ground_truth"


def truth_mask(turns, speaker, n, hop_s):
    m = np.zeros(n, dtype=bool)
    for t in turns:
        if speaker is None or t["speaker"] == speaker:
            m[int(t["start"] / hop_s): int(t["end"] / hop_s)] = True
    return m


def baseline_split_mask(y, sr, n, top_db=30):
    _, hop = frame_params(sr)
    m = np.zeros(n, dtype=bool)
    for s, e in librosa.effects.split(y, top_db=top_db, frame_length=400, hop_length=hop):
        m[s // hop: e // hop] = True
    return m


def scores(gt, pred):
    return {"precision": precision_score(gt, pred, zero_division=0),
            "recall": recall_score(gt, pred, zero_division=0),
            "f1": f1_score(gt, pred, zero_division=0)}


def evaluate_music_filter():
    """Appels « attente musicale » : VAD et indicateurs AVEC et SANS les filtres anti-musique/bruit."""
    from learning import compute_kpis
    rows = []
    files = [p for p in list_audio_files(C.DATA_RAW / "synthetic") if "attente_musicale" in p.stem]
    for path in files:
        truth = json.loads((GT_DIR / f"{path.stem}.json").read_text(encoding="utf-8"))
        call = preprocess_file(path, save=False)
        for on in (False, True):
            C.VAD_MUSIC_FILTER = on
            flat_max = C.VAD_FLATNESS_MAX
            C.VAD_FLATNESS_MAX = flat_max if on else 1.01
            cf = extract_features(call)
            C.VAD_FLATNESS_MAX = flat_max
            n, hop = len(cf.times), cf.hop_s
            k = compute_kpis(cf)
            gt_speech = truth_mask(truth["turns"], None, n, hop)
            row = {"call": path.stem, "filtres": "avec" if on else "sans",
                   "f1_agent": scores(truth_mask(truth["turns"], "agent", n, hop), cf.channels["agent"].vad)["f1"],
                   "f1_client": scores(truth_mask(truth["turns"], "client", n, hop), cf.channels["client"].vad)["f1"],
                   "parole_mesuree_pct": k["speech_pct"], "parole_reelle_pct": 100 * gt_speech.mean(),
                   "plus_long_silence_s": k["max_silence_s"],
                   "plus_longue_attente_reelle_s": max(b - a for a, b in truth["music"]) if truth["music"] else 0}
            rows.append(row)
    C.VAD_MUSIC_FILTER = True
    df = pd.DataFrame(rows)
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(C.REPORTS / "evaluation_filtre_musique.csv", index=False, encoding="utf-8-sig")
    return df


def evaluate_vad():
    rows = []
    for path in list_audio_files(C.DATA_RAW / "synthetic"):
        gt_file = GT_DIR / f"{path.stem}.json"
        if not gt_file.exists():
            continue
        truth = json.loads(gt_file.read_text(encoding="utf-8"))
        call = preprocess_file(path, save=False)
        cf = extract_features(call)
        n, hop = len(cf.times), cf.hop_s
        if call.mode == "stereo":
            for role in ("agent", "client"):
                gt = truth_mask(truth["turns"], role, n, hop)
                ours = scores(gt, cf.channels[role].vad)
                base = scores(gt, baseline_split_mask(call.raw_channels[role], call.sr, n))
                rows.append({"call": path.stem, "mode": "stereo", "canal": role,
                             **{f"vad_{k}": v for k, v in ours.items()},
                             **{f"baseline_{k}": v for k, v in base.items()}})
        else:
            gt = truth_mask(truth["turns"], None, n, hop)
            ours = scores(gt, cf.channels["mix"].vad)
            base = scores(gt, baseline_split_mask(call.raw_channels["mix"], call.sr, n))
            ga, gc = truth_mask(truth["turns"], "agent", n, hop), truth_mask(truth["turns"], "client", n, hop)
            alone = (ga ^ gc) & cf.channels["mix"].vad
            pa = cf.channels["agent"].vad
            diar = float(np.mean(pa[alone] == ga[alone])) if alone.any() else np.nan
            rows.append({"call": path.stem, "mode": "mono", "canal": "mix",
                         **{f"vad_{k}": v for k, v in ours.items()},
                         **{f"baseline_{k}": v for k, v in base.items()},
                         "diarisation_acc": diar})
    df = pd.DataFrame(rows)
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(C.REPORTS / "evaluation_vad.csv", index=False, encoding="utf-8-sig")
    return df


def evaluate_clusters(kpi_df: pd.DataFrame):
    scen = kpi_df["call"].str.extract(r"_(normal|escalade|silences|monologue_agent|attente_musicale)$")[0]
    # Une mise en attente musicale est, côté métier, une mise en attente : même dynamique attendue
    scen = scen.replace({"attente_musicale": "silences"})
    ok = scen.notna()
    if ok.sum() < 4:
        return None, None
    ari = adjusted_rand_score(scen[ok], kpi_df.loc[ok, "cluster"])
    table = pd.crosstab(scen[ok].rename("scénario réel"), kpi_df.loc[ok, "dynamique"])
    table.to_csv(C.REPORTS / "evaluation_clusters.csv", encoding="utf-8-sig")
    return ari, table


# ------------------------------------------------------------------------------------------
def evaluate_transcripts(prepared_dir=None, tol_before=1.0, tol_after=2.0):
    """Validation de la VAD sur de VRAIS appels (Axon) grâce aux transcriptions horodatées.

    Chaque prise de parole transcrite a une heure de début (à la seconde). On vérifie qu'il y a
    de la parole détectée dans la fenêtre [t - 1 s, t + 2 s] : c'est la « couverture » des
    prises de parole. Pour juger si ce score est significatif, on le compare :
      - à la méthode de base (librosa.effects.split) ;
      - au hasard : la même mesure à des instants tirés au hasard dans l'appel.
    Les transcriptions n'ont ni heure de fin ni nom du locuteur : c'est une validation
    partielle, pas une vérité terrain complète comme pour les appels synthétiques.
    """
    from pathlib import Path
    prepared_dir = Path(prepared_dir or C.DATA_RAW / "kaggle_prepared" / "axon")
    rng = np.random.default_rng(0)
    rows = []
    for meta_file in sorted(prepared_dir.glob("*.json")):
        wav = meta_file.with_suffix(".wav")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        ts = np.array([u["t"] for u in meta["utterances"]], dtype=float)
        if not wav.exists() or len(ts) < 5:
            continue
        call = preprocess_file(wav, save=False)
        cf = extract_features(call)
        n, hop = len(cf.times), cf.hop_s
        ours = cf.channels["mix"].vad
        base = baseline_split_mask(call.raw_channels["mix"], call.sr, n)
        ts = ts[ts < n * hop]

        def coverage(mask, times):
            hits = [mask[max(0, int((t - tol_before) / hop)): int((t + tol_after) / hop)].any() for t in times]
            return float(np.mean(hits))

        rand_t = rng.uniform(0, n * hop, size=500)

        # Test inverse : chaque long silence détecté (> 3 s) doit être vide de toute prise de
        # parole transcrite (marge de 1 s à chaque bord, les horodatages étant à la seconde).
        sil = [(s * hop, e * hop) for v, s, e in _runs_mask(~ours) if v and (e - s) * hop > C.LONG_SILENCE_S]

        def silences_ok(intervals):
            if not intervals:
                return np.nan
            return float(np.mean([not np.any((ts > a + 1) & (ts < b - 1)) for a, b in intervals]))

        rand_sil = []
        for a, b in sil:                                  # mêmes durées, placées au hasard
            for _ in range(20):
                st = rng.uniform(0, n * hop - (b - a))
                rand_sil.append((st, st + b - a))
        rows.append({"call": wav.stem, "n_prises_de_parole": len(ts),
                     "couverture_vad": coverage(ours, ts),
                     "couverture_baseline": coverage(base, ts),
                     "couverture_hasard_vad": coverage(ours, rand_t),
                     "silences_longs": len(sil),
                     "silences_confirmes": silences_ok(sil),
                     "silences_hasard": silences_ok(rand_sil),
                     "parole_detectee_pct": 100 * float(ours.mean()),
                     "segments_detectes": int(sum(1 for v, s, e in _runs_mask(ours) if v))})
    df = pd.DataFrame(rows)
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(C.REPORTS / "evaluation_transcriptions.csv", index=False, encoding="utf-8-sig")
    return df


def _runs_mask(mask):
    from features import _runs
    return _runs(mask)


# ------------------------------------------------------------------------------------------
NEG_WORDS = ("frustrat", "confus", "concern", "anxi", "embarrass", "ashamed", "worried",
             "upset", "angry", "irritat", "deceiv", "hesitant")
POS_WORDS = ("cooperative", "patient", "calm", "polite", "respectful", "appreciation",
             "satisf", "willing", "open to", "engaged", "curious")


def sentiment_label(text: str):
    """Classement par mots-clés du sentiment client décrit dans les résumés Axon (en anglais).
    score = nb de mots négatifs - nb de mots positifs ; > 0 -> « négatif », sinon « neutre/positif »."""
    t = text.lower()
    neg = sum(t.count(w) for w in NEG_WORDS)
    pos = sum(t.count(w) for w in POS_WORDS)
    return neg - pos, ("négatif" if neg - pos > 0 else "neutre/positif"), neg, pos


def compare_sentiment(prepared_dir=None):
    """Croise le sentiment décrit par les résumés Axon avec nos indicateurs acoustiques.
    Les résumés vides ou recopiés d'un autre appel (texte identique) sont écartés."""
    from pathlib import Path
    prepared_dir = Path(prepared_dir or C.DATA_RAW / "kaggle_prepared" / "axon")
    kpi = pd.read_csv(C.REPORTS / "kpi_corpus.csv").set_index("call")
    metas = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(prepared_dir.glob("*.json"))}
    texts = pd.Series({k: m["sentiment"] for k, m in metas.items()})
    duplicated = set(texts[texts.duplicated(keep="first") & (texts != "")].index)
    rows = []
    for call, m in metas.items():
        if not m["sentiment"]:
            excl = "résumé sans sentiment"
        elif call in duplicated:
            excl = "sentiment recopié d'un autre appel"
        else:
            excl = ""
        score, label, neg, pos = sentiment_label(m["sentiment"])
        k = kpi.loc[call] if call in kpi.index else None
        rows.append({"call": call, "exclu": excl, "mots_negatifs": neg, "mots_positifs": pos,
                     "sentiment": "" if excl else label,
                     "dynamique": None if k is None else k["dynamique"],
                     "parole_pct": None if k is None else round(k["speech_pct"], 1),
                     "silences_3s": None if k is None else int(k["n_long_silences"]),
                     "plus_long_silence_s": None if k is None else round(k["max_silence_s"], 1),
                     "part_client_pct": None if k is None else round(100 - k["agent_share_pct"], 1),
                     "energie_client_fin_debut_db": None if k is None else round(k["client_energy_delta_db"], 1)})
    df = pd.DataFrame(rows)
    df.to_csv(C.REPORTS / "comparaison_sentiment.csv", index=False, encoding="utf-8-sig")
    return df
