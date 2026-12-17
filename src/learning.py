"""
ÉTAPE 3 — APPRENTISSAGE : modélisation et agrégation statistique des indicateurs métiers.

3a. Pour chaque appel, on transforme les masques VAD et les courbes d'énergie de l'étape 2
    en INDICATEURS MÉTIERS (KPI) temporels : % de parole, part de l'agent, silences,
    chevauchements, rythme des tours de parole, évolution de l'énergie...
3b. Agrégation statistique sur tout le corpus -> « profil de référence » (moyenne, écart-type,
    percentiles P10/P50/P90). Il sert à dire si un nouvel appel est normal ou atypique.
3c. Modélisation non supervisée : K-Means sur les KPI standardisés pour découvrir des
    DYNAMIQUES D'APPEL types. Le nombre de groupes k est choisi par le score de silhouette.
    Chaque groupe reçoit un nom métier d'après son centroïde.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import config as C
from features import CallFeatures, _runs

# Indicateurs utilisés pour la modélisation des dynamiques d'appel
MODEL_FEATURES = [
    "speech_pct", "agent_share_pct", "overlap_pct", "turns_per_min",
    "max_silence_s", "n_long_silences", "client_mean_turn_s", "client_energy_slope_db_min",
]

ARCHETYPES = {
    "Échange équilibré": None,
    "Longs silences / mise en attente": {"max_silence_s": 1, "n_long_silences": 1, "speech_pct": -1},
    "Agent dominant (monologue)": {"agent_share_pct": 1.5, "turns_per_min": -0.5},
    "Tension / escalade client": {"client_energy_slope_db_min": 1, "overlap_pct": 1,
                                  "client_mean_turn_s": 1, "agent_share_pct": -0.5},
    # Ajouté après les vrais appels : client très présent, échanges rapides, sans montée d'énergie
    "Échange rapide, client très présent": {"agent_share_pct": -1, "turns_per_min": 1, "overlap_pct": 0.5},
}


# ---------------------------------------------------------------------------------- 3a
def compute_kpis(cf: CallFeatures) -> dict:
    hop = cf.hop_s
    a, c = cf.channels["agent"], cf.channels["client"]
    n = len(a.vad)
    agent, client = a.vad, c.vad
    speech = agent | client
    overlap = agent & client
    silence = ~speech

    # Silences communs (personne ne parle), sans compter le début et la fin d'enregistrement
    sil_runs = [(s, e) for v, s, e in _runs(silence) if v and s > 0 and e < n]
    sil_durs = np.array([(e - s) * hop for s, e in sil_runs]) if sil_runs else np.array([0.0])
    sil_durs = sil_durs[sil_durs >= C.VAD_MIN_SILENCE_S] if (sil_durs >= C.VAD_MIN_SILENCE_S).any() else np.array([0.0])

    # Tours de parole : suite des locuteurs « seuls » à parler
    who = np.where(agent & ~client, 1, np.where(client & ~agent, 2, 0))
    spk = [int(np.bincount(who[s:e]).argmax()) for v, s, e in _runs(who > 0) if v]
    spk_runs = [k for i, k in enumerate(spk) if i == 0 or k != spk[i - 1]]
    n_turns = len(spk_runs)

    overlap_runs = [(e - s) * hop for v, s, e in _runs(overlap) if v and (e - s) * hop >= 0.3]
    seg_len = lambda segs: float(np.mean([e - s for s, e in segs])) if segs else 0.0
    duration = n * hop
    agent_t, client_t = agent.sum() * hop, client.sum() * hop

    def mean_e(ch):
        return float(np.mean(ch.energy_db[ch.vad])) if ch.vad.any() else np.nan

    def delta_e(ch):  # énergie de fin (3 dernières tranches) - début (3 premières)
        s = ch.slice_energy_db
        return float(np.nanmean(s[-3:]) - np.nanmean(s[:3])) if np.isfinite(s).sum() >= 4 else 0.0

    k = {
        "call": cf.name, "mode": cf.mode,
        "duration_s": round(duration, 2),
        "speech_pct": 100 * speech.mean(),
        "silence_pct": 100 * silence.mean(),
        "agent_talk_pct": 100 * agent.mean(),
        "client_talk_pct": 100 * client.mean(),
        "agent_share_pct": 100 * agent_t / max(agent_t + client_t, 1e-9),
        "overlap_pct": 100 * overlap.mean(),
        "n_interruptions": len(overlap_runs),
        "n_turns": n_turns,
        "turns_per_min": n_turns / max(duration / 60, 1e-9),
        "agent_mean_turn_s": seg_len(a.segments),
        "client_mean_turn_s": seg_len(c.segments),
        "total_silence_s": float(silence.sum() * hop),
        "mean_silence_s": float(np.mean(sil_durs)),
        "max_silence_s": float(np.max(sil_durs)),
        "n_long_silences": int((sil_durs > C.LONG_SILENCE_S).sum()),
        "agent_energy_db": mean_e(a), "client_energy_db": mean_e(c),
        "agent_energy_slope_db_min": a.energy_slope_db_per_min,
        "client_energy_slope_db_min": c.energy_slope_db_per_min,
        "client_energy_delta_db": delta_e(c),
    }
    return {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in k.items()}


# ---------------------------------------------------------------------------------- 3b
def reference_profile(df: pd.DataFrame) -> dict:
    num = df.select_dtypes("number")
    return {col: {"mean": float(num[col].mean()), "std": float(num[col].std(ddof=0)),
                  "p10": float(num[col].quantile(.1)), "p50": float(num[col].median()),
                  "p90": float(num[col].quantile(.9))} for col in num.columns}


# ---------------------------------------------------------------------------------- 3c
NAME_THRESHOLD = 0.6   # écart moyen (en écarts-types) au-delà duquel un groupe reçoit un nom typé


def name_clusters(centroids_z: np.ndarray) -> list[str]:
    """Donne un nom métier à chaque centroïde (coordonnées standardisées, z-scores).

    Pour chaque type d'appel, score = moyenne pondérée des z-scores qui le caractérisent
    (ex. « Longs silences » : plus long silence élevé, nb de silences > 3 s élevé, % de parole bas).
    Un groupe prend le nom du type au meilleur score si ce score dépasse 0,6 écart-type ;
    sinon il est proche de la moyenne du corpus : « Échange équilibré ».
    """
    idx = {f: i for i, f in enumerate(MODEL_FEATURES)}
    names = []
    for cz in centroids_z:
        best, best_score = "Échange équilibré", NAME_THRESHOLD
        for nm, w in ARCHETYPES.items():
            if w is None:
                continue
            score = sum(v * cz[idx[f]] for f, v in w.items()) / sum(abs(v) for v in w.values())
            if score > best_score:
                best, best_score = nm, score
        names.append(best)
    seen = {}
    for i, nm in enumerate(names):                      # noms uniques si deux groupes se ressemblent
        seen[nm] = seen.get(nm, 0) + 1
        if seen[nm] > 1:
            names[i] = f"{nm} ({seen[nm]})"
    return names


def fit_dynamics_model(df: pd.DataFrame) -> dict:
    X = df[MODEL_FEATURES].fillna(0).to_numpy()
    scaler = StandardScaler().fit(X)
    Xz = scaler.transform(X)
    # Taille minimale d'un groupe : un groupe de 1 ou 2 appels n'est pas une « dynamique »
    # mais un cas isolé (sur-apprentissage). On écarte les k qui en produisent.
    min_size = max(3, int(0.05 * len(df)))
    results, valid = {}, []
    for k in C.K_RANGE:
        if k >= len(df):
            break
        km = KMeans(n_clusters=k, n_init=20, random_state=C.RANDOM_STATE).fit(Xz)
        results[k] = (silhouette_score(Xz, km.labels_), km)
        if np.bincount(km.labels_).min() >= min_size:
            valid.append(k)
    best_k = max(valid or results, key=lambda k: results[k][0])
    km = results[best_k][1]
    names = name_clusters(km.cluster_centers_)
    return {"scaler": scaler, "kmeans": km, "k": best_k, "cluster_names": names,
            "silhouettes": {k: round(float(v[0]), 3) for k, v in results.items()},
            "k_valides": valid, "taille_min_groupe": min_size,
            "features": MODEL_FEATURES, "role_rule": C.ROLE_RULE, "sr": C.TARGET_SR}


def train(kpi_rows: list[dict]) -> tuple[pd.DataFrame, dict]:
    C.MODELS.mkdir(parents=True, exist_ok=True)
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(kpi_rows)
    model = fit_dynamics_model(df)
    labels = model["kmeans"].labels_
    df["cluster"] = labels
    df["dynamique"] = [model["cluster_names"][l] for l in labels]
    profile = reference_profile(df.drop(columns=["cluster"]))

    df.to_csv(C.REPORTS / "kpi_corpus.csv", index=False, encoding="utf-8-sig")
    (C.MODELS / "reference_profile.json").write_text(json.dumps(profile, indent=1, ensure_ascii=False),
                                                    encoding="utf-8")
    joblib.dump(model, C.MODELS / "dynamics_model.joblib")

    summary = df.groupby("dynamique")[MODEL_FEATURES].mean().round(2)
    summary.insert(0, "n_appels", df.groupby("dynamique").size())
    summary.to_csv(C.REPORTS / "profil_par_dynamique.csv", encoding="utf-8-sig")
    return df, model
