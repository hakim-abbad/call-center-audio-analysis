"""
ÉTAPE 4 — RECONNAISSANCE / INFÉRENCE : dynamique d'appel + indicateurs textuels.

Pour un NOUVEL appel :
  1. Étapes 1 et 2 (prétraitement, VAD, énergie) puis calcul des KPI (étape 3a).
  2. Standardisation avec le scaler appris, puis affectation au centroïde K-Means le plus
     proche -> dynamique reconnue. La « confiance » est un softmax des distances inverses.
  3. Comparaison au profil de référence (z-score, percentiles) -> indicateurs atypiques.
  4. Alertes métiers par règles explicites (silences > 3 s, monopolisation, interruptions,
     montée d'énergie du client).
  5. Affichage d'un rapport texte (console + .txt + .json) et d'une figure.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

import config as C
from features import extract_features
from learning import compute_kpis
from preprocessing import preprocess_file


def load_model():
    model = joblib.load(C.MODELS / "dynamics_model.joblib")
    profile = json.loads((C.MODELS / "reference_profile.json").read_text(encoding="utf-8"))
    C.ROLE_RULE = model.get("role_rule", C.ROLE_RULE)   # même règle qu'à l'apprentissage
    return model, profile


def predict_dynamics(kpis: dict, model: dict) -> dict:
    x = np.array([[kpis[f] if kpis[f] == kpis[f] else 0 for f in model["features"]]])
    xz = model["scaler"].transform(x)
    d = np.linalg.norm(model["kmeans"].cluster_centers_ - xz, axis=1)
    p = np.exp(-d) / np.exp(-d).sum()
    best = int(np.argmin(d))
    return {"cluster": best, "dynamique": model["cluster_names"][best],
            "confiance": round(float(p[best]), 3),
            "probas": {model["cluster_names"][i]: round(float(v), 3) for i, v in enumerate(p)}}


def business_alerts(k: dict, profile: dict) -> list[str]:
    alerts = []
    if k["n_long_silences"] > 0:
        alerts.append(f"{k['n_long_silences']} silence(s) de plus de {C.LONG_SILENCE_S:.0f} s "
                      f"(le plus long : {k['max_silence_s']:.1f} s) : attente ou « dead air »")
    if k["agent_share_pct"] > 70:
        alerts.append(f"L'agent monopolise la parole ({k['agent_share_pct']:.0f} % du temps de parole)")
    if k["agent_share_pct"] < 35:
        alerts.append(f"Le client parle beaucoup plus que l'agent ({100 - k['agent_share_pct']:.0f} %)")
    if k["overlap_pct"] > 4 or k["n_interruptions"] >= 5:
        alerts.append(f"Nombreuses interruptions : {k['n_interruptions']} chevauchements "
                      f"({k['overlap_pct']:.1f} % de l'appel)")
    if k["client_energy_slope_db_min"] > 1.5 and k["client_energy_delta_db"] > 3:
        alerts.append(f"Montée de l'énergie vocale du client (+{k['client_energy_delta_db']:.1f} dB "
                      "entre le début et la fin) : possible mécontentement")
    if k["speech_pct"] < 55:
        alerts.append(f"Appel peu actif : seulement {k['speech_pct']:.0f} % de parole")
    # Écarts au profil de référence (|z| > 2)
    for f in ("speech_pct", "agent_share_pct", "max_silence_s", "turns_per_min"):
        st = profile.get(f)
        if st and st["std"] > 0:
            z = (k[f] - st["mean"]) / st["std"]
            if abs(z) > 2:
                alerts.append(f"Indicateur atypique « {f} » = {k[f]:.1f} (z = {z:+.1f} par rapport au corpus)")
    return alerts


def format_report(k: dict, pred: dict, alerts: list[str]) -> str:
    L = []
    L.append("=" * 66)
    L.append(f" ANALYSE DE L'APPEL : {k['call']}   ({k['mode']}, {k['duration_s']:.0f} s)")
    L.append("=" * 66)
    L.append(f" Dynamique reconnue   : {pred['dynamique']}  (confiance {100 * pred['confiance']:.0f} %)")
    L.append("-" * 66)
    L.append(" RÉPARTITION DU TEMPS")
    L.append(f"   Parole totale      : {k['speech_pct']:5.1f} %")
    L.append(f"   Silence            : {k['silence_pct']:5.1f} %   ({k['total_silence_s']:.1f} s)")
    L.append(f"   Agent              : {k['agent_talk_pct']:5.1f} % de l'appel")
    L.append(f"   Client             : {k['client_talk_pct']:5.1f} % de l'appel")
    L.append(f"   Part de l'agent    : {k['agent_share_pct']:5.1f} % du temps de parole")
    L.append(f"   Chevauchements     : {k['overlap_pct']:5.1f} %   ({k['n_interruptions']} interruptions)")
    L.append(" SILENCES")
    L.append(f"   Durée moyenne      : {k['mean_silence_s']:.2f} s")
    L.append(f"   Plus long silence  : {k['max_silence_s']:.2f} s")
    L.append(f"   Silences > {C.LONG_SILENCE_S:.0f} s     : {k['n_long_silences']}")
    L.append(" DYNAMIQUE")
    L.append(f"   Tours de parole    : {k['n_turns']}  ({k['turns_per_min']:.1f} / min)")
    L.append(f"   Tour moyen agent   : {k['agent_mean_turn_s']:.1f} s   | client : {k['client_mean_turn_s']:.1f} s")
    L.append(f"   Pente énergie client : {k['client_energy_slope_db_min']:+.2f} dB/min "
             f"(fin - début : {k['client_energy_delta_db']:+.1f} dB)")
    L.append("-" * 66)
    L.append(" ALERTES" if alerts else " ALERTES : aucune")
    L += [f"   ! {a}" for a in alerts]
    L.append("=" * 66)
    return "\n".join(L)


def analyze_call(path: Path, model=None, profile=None, make_figure=True, verbose=True):
    if model is None:
        model, profile = load_model()
    call = preprocess_file(Path(path))
    cf = extract_features(call)
    kpis = compute_kpis(cf)
    pred = predict_dynamics(kpis, model)
    alerts = business_alerts(kpis, profile)
    report = format_report(kpis, pred, alerts)
    out = C.REPORTS / "appels"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cf.name}.txt").write_text(report + "\n", encoding="utf-8")
    (out / f"{cf.name}.json").write_text(json.dumps({"kpis": kpis, "prediction": pred, "alertes": alerts},
                                                    indent=1, ensure_ascii=False), encoding="utf-8")
    if make_figure:
        from visualize import plot_call
        plot_call(call, cf, kpis, pred)
    if verbose:
        print(report)
    return kpis, pred, alerts
