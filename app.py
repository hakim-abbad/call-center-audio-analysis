"""
Interface de démonstration — Call Center Audio Analysis.

Lancement :  streamlit run app.py
Puis ouvrir l'adresse affichée (http://localhost:8501).

On choisit un modèle (appris sur les vrais appels Kaggle ou sur les appels synthétiques),
puis un appel : fichier déposé ou exemple du projet. L'application enchaîne les 4 étapes et
affiche la dynamique reconnue, les indicateurs, les alertes et la figure de l'appel.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import config as C  # noqa: E402

MODELS = {"Vrais appels (Kaggle)": "outputs/kaggle", "Appels synthétiques": "outputs/synthetic"}
EXAMPLE_DIRS = [C.DATA_RAW / "kaggle_prepared", C.DATA_RAW / "synthetic"]

st.set_page_config(page_title="Call Center Audio Analysis", layout="wide")
st.title("Call Center Audio Analysis")
st.caption("Sujet 28 · séparation agent / client, VAD, énergie, indicateurs métiers, dynamique d'appel")

with st.sidebar:
    st.header("Modèle")
    model_name = st.radio("Appris sur", list(MODELS), index=0)
    out_dir = MODELS[model_name]
    if not (ROOT / out_dir / "models" / "dynamics_model.joblib").exists():
        st.error(f"Modèle absent. Lancez d'abord :\n\n`python main.py --out {out_dir} train ...`")
        st.stop()
    st.header("Appel")
    source = st.radio("Source", ["Exemple du projet", "Déposer un fichier"], index=0)
    path = None
    if source == "Déposer un fichier":
        up = st.file_uploader("Fichier audio", type=[e.strip(".") for e in C.AUDIO_EXTENSIONS])
        if up is not None:
            tmp = Path(tempfile.gettempdir()) / "callcenter_upload"
            tmp.mkdir(exist_ok=True)
            path = tmp / up.name
            path.write_bytes(up.getbuffer())
    else:
        examples = sorted(p for d in EXAMPLE_DIRS if d.exists() for p in d.rglob("*.wav"))
        if not examples:
            st.warning("Aucun exemple trouvé dans data/raw.")
        else:
            labels = [str(p.relative_to(C.DATA_RAW)) for p in examples]
            default = next((i for i, l in enumerate(labels) if "axon_EN_customer_support" in l), 0)
            path = examples[labels.index(st.selectbox("Exemple", labels, index=default))]
    go = st.button("Analyser", type="primary", disabled=path is None)


@st.cache_resource
def load(out: str):
    from recognition import load_model
    C.set_outputs(out)
    return load_model()


if go and path is not None:
    C.set_outputs(out_dir)
    model, profile = load(out_dir)
    C.ROLE_RULE = model.get("role_rule", C.ROLE_RULE)
    from recognition import analyze_call
    with st.spinner(f"Analyse de {path.name}..."):
        kpis, pred, alerts = analyze_call(path, model, profile, make_figure=True, verbose=False)

    st.subheader(f"Dynamique reconnue : {pred['dynamique']}")
    st.progress(pred["confiance"], text=f"Confiance {100 * pred['confiance']:.0f} %")

    c = st.columns(5)
    c[0].metric("Parole", f"{kpis['speech_pct']:.0f} %")
    c[1].metric("Silence", f"{kpis['silence_pct']:.0f} % ({kpis['total_silence_s']:.0f} s)")
    c[2].metric("Part de l'agent", f"{kpis['agent_share_pct']:.0f} %")
    c[3].metric("Plus long silence", f"{kpis['max_silence_s']:.1f} s")
    c[4].metric("Silences > 3 s", f"{kpis['n_long_silences']}")
    c = st.columns(5)
    c[0].metric("Durée", f"{kpis['duration_s'] / 60:.1f} min")
    c[1].metric("Mode", kpis["mode"])
    c[2].metric("Interruptions", f"{kpis['n_interruptions']}")
    c[3].metric("Tours de parole / min", f"{kpis['turns_per_min']:.1f}")
    c[4].metric("Énergie client fin − début", f"{kpis['client_energy_delta_db']:+.1f} dB")

    st.subheader("Alertes")
    if alerts:
        for a in alerts:
            st.warning(a)
    else:
        st.success("Aucune alerte")

    fig = C.FIGURES / "appels" / f"{Path(path).stem}.png"
    if fig.exists():
        st.image(str(fig))

    with st.expander("Probabilités par dynamique et indicateurs complets"):
        st.bar_chart(pred["probas"], horizontal=True)
        st.json(kpis)
    st.download_button("Télécharger le rapport (JSON)",
                       json.dumps({"kpis": kpis, "prediction": pred, "alertes": alerts}, indent=1, ensure_ascii=False),
                       file_name=f"{Path(path).stem}.json", mime="application/json")
elif not go:
    st.info("Choisissez un appel dans le panneau de gauche, puis cliquez sur « Analyser ».")
