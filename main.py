"""
Call Center Audio Analysis — point d'entrée du pipeline.

Données réelles (Kaggle) :
  python main.py prepare                              # InfoBay -> stéréo, Axon -> wav + transcriptions
  python main.py --out outputs/kaggle train --data data/raw/kaggle_prepared
  python main.py --out outputs/kaggle evaluate-real   # VAD vs transcriptions Axon
  python main.py --out outputs/kaggle analyze data/raw/kaggle_prepared/infobay/infobay_english_01.wav

Données synthétiques (vérité terrain exacte) :
  python main.py all                                  # generate + train + evaluate + analyze
                                                      # résultats dans outputs/synthetic

Options globales (avant la commande) :
  --out DOSSIER     où ranger figures / rapports / modèle (défaut : outputs/synthetic)
  --roles most|first  qui est l'agent quand les rôles sont inconnus (défaut : most)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config as C  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):          # accents corrects dans le terminal Windows
    sys.stdout.reconfigure(encoding="utf-8")


def cmd_generate(_args):
    import synth_data
    synth_data.main()
    synth_data.main_music()


def cmd_prepare(_args):
    from kaggle_adapter import prepare_all
    rows = prepare_all()
    for r in rows:
        extra = r.get("ignored_tracks") or ""
        print(f"  {r['call']:40s} {r['source']:8s} {r['mode']:6s} {r['duration_s']:7.1f} s  {extra}")
    print(f"  -> {sum(1 for r in rows if 'DOUBLON' not in str(r.get('ignored_tracks')))} appels prêts dans "
          f"{C.DATA_RAW / 'kaggle_prepared'} (détail : manifest.csv)")


def _cached_kpis(f: Path):
    """Les KPI d'un appel sont mis en cache : relancer `train` ne recalcule que les nouveaux fichiers."""
    from features import extract_features
    from learning import compute_kpis
    from preprocessing import preprocess_file
    st = f.stat()
    key = {"size": st.st_size, "mtime": int(st.st_mtime), "sr": C.TARGET_SR, "roles": C.ROLE_RULE,
           "version": C.PIPELINE_VERSION, "vad": [C.VAD_MARGIN_DB, C.VAD_FLATNESS_MAX,
                                                  C.VAD_MUSIC_FILTER, C.VAD_FLUX_MIN]}
    cache = C.CACHE / f"{f.stem}.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        if d.get("key") == key:
            return d["kpis"], "cache", d["kpis"]["mode"]
    call = preprocess_file(f)
    k = compute_kpis(extract_features(call))
    C.CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"key": key, "kpis": k}, ensure_ascii=False), encoding="utf-8")
    return k, f"{call.duration:6.1f} s", call.mode


def cmd_train(args):
    from learning import train
    from preprocessing import list_audio_files
    from visualize import plot_corpus

    files = list_audio_files(Path(args.data))
    if not files:
        sys.exit(f"Aucun fichier audio dans {args.data}.")
    print(f"[Étapes 1-2] Prétraitement + extraction sur {len(files)} appels  (sorties : {C.OUTPUTS})")
    rows, t0 = [], time.time()
    for i, f in enumerate(files, 1):
        try:
            k, info, mode = _cached_kpis(f)
            rows.append(k)
            print(f"  {i:3d}/{len(files)}  {f.name:40s} {mode:11s} {info}", flush=True)
        except Exception as e:  # un fichier corrompu ne doit pas bloquer tout le corpus
            print(f"  {i:3d}/{len(files)}  {f.name:40s} ERREUR : {e}", flush=True)
    print(f"  -> {len(rows)} appels traités en {time.time() - t0:.1f} s")

    print("[Étape 3] Agrégation statistique + modélisation des dynamiques...")
    df, model = train(rows)
    plot_corpus(df, model)
    print(f"  silhouette par k : {model['silhouettes']}  ->  k retenu = {model['k']}")
    print(df.groupby("dynamique").size().to_string())
    print(f"  Fichiers : {C.REPORTS / 'kpi_corpus.csv'}, {C.MODELS / 'dynamics_model.joblib'}")


def cmd_analyze(args):
    from recognition import analyze_call, load_model
    model, profile = load_model()
    for f in args.files:
        analyze_call(Path(f), model, profile)
    print(f"Rapports : {C.REPORTS / 'appels'}  |  Figures : {C.FIGURES / 'appels'}")


def cmd_evaluate(_args):
    import pandas as pd
    from evaluation import evaluate_clusters, evaluate_vad

    print("[Évaluation] VAD trame par trame vs vérité terrain (appels synthétiques)...")
    df = evaluate_vad()
    cols = ["vad_precision", "vad_recall", "vad_f1", "baseline_precision", "baseline_recall", "baseline_f1"]
    print(df.groupby(["mode", "canal"])[cols].mean().round(3).to_string())
    if "diarisation_acc" in df:
        print(f"  Diarisation mono : {100 * df['diarisation_acc'].mean():.1f} % de trames bien attribuées")
    kpi = C.REPORTS / "kpi_corpus.csv"
    if kpi.exists():
        ari, table = evaluate_clusters(pd.read_csv(kpi))
        if ari is not None:
            print(f"[Évaluation] Groupes vs scénarios réels : indice de Rand ajusté = {ari:.3f}")
            print(table.to_string())


def cmd_evaluate_music(_args):
    from evaluation import evaluate_music_filter
    print("[Évaluation] Filtres anti-musique / anti-bruit sur les appels « attente musicale »...")
    df = evaluate_music_filter()
    if df.empty:
        sys.exit("Aucun appel « attente musicale » : python main.py generate-music")
    print(df.round(3).to_string(index=False))
    print(df.groupby("filtres")[["f1_agent", "f1_client", "parole_mesuree_pct", "parole_reelle_pct",
                                 "plus_long_silence_s", "plus_longue_attente_reelle_s"]].mean().round(3).to_string())


def cmd_compare_sentiment(_args):
    from evaluation import compare_sentiment
    print("[Analyse] Sentiment client des résumés Axon vs indicateurs acoustiques...")
    df = compare_sentiment()
    import pandas as pd
    pd.set_option("display.width", 220)
    print(df.to_string(index=False))
    ok = df[df["exclu"] == ""]
    print(ok.groupby("sentiment")[["parole_pct", "silences_3s", "plus_long_silence_s", "part_client_pct",
                                   "energie_client_fin_debut_db"]].mean().round(1).to_string())


def cmd_generate_music(_args):
    import synth_data
    synth_data.main_music()


def cmd_evaluate_real(_args):
    from evaluation import evaluate_transcripts
    print("[Évaluation] VAD vs transcriptions horodatées (appels réels Axon)...")
    df = evaluate_transcripts()
    if df.empty:
        sys.exit("Aucune transcription : lance d'abord  python main.py prepare")
    print(df.round(3).to_string(index=False))
    print(f"  Moyenne : couverture VAD {100 * df['couverture_vad'].mean():.1f} %  |  "
          f"baseline {100 * df['couverture_baseline'].mean():.1f} %  |  "
          f"hasard {100 * df['couverture_hasard_vad'].mean():.1f} %")
    tot = df["silences_longs"].sum()
    ok = (df["silences_confirmes"] * df["silences_longs"]).sum()
    rnd = (df["silences_hasard"] * df["silences_longs"]).sum()
    print(f"  Silences > {C.LONG_SILENCE_S:.0f} s détectés : {tot}  |  vides de parole transcrite : "
          f"{100 * ok / max(tot, 1):.1f} %  (mêmes durées placées au hasard : {100 * rnd / max(tot, 1):.1f} %)")


def cmd_all(args):
    C.set_outputs("outputs/synthetic")
    C.ROLE_RULE = "first"                      # dans le générateur, l'agent parle toujours en premier
    if not any((C.DATA_RAW / "synthetic").glob("*.wav")):
        cmd_generate(args)
    args.data = str(C.DATA_RAW / "synthetic")
    cmd_train(args)
    cmd_evaluate(args)
    demo = sorted((C.DATA_RAW / "synthetic").glob("*.wav"))
    picks = [next(p for p in demo if s in p.stem) for s in ("_normal", "_escalade", "_silences", "_monologue", "mono_")]
    args.files = [str(p) for p in picks]
    cmd_analyze(args)


def main():
    p = argparse.ArgumentParser(description="Call Center Audio Analysis")
    p.add_argument("--out", default="outputs/synthetic", help="dossier des sorties (un par corpus)")
    p.add_argument("--roles", choices=["most", "first"], default=None,
                   help="qui est l'agent quand les rôles sont inconnus (défaut : config.ROLE_RULE)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate")
    sub.add_parser("prepare")
    t = sub.add_parser("train")
    t.add_argument("--data", default=str(C.DATA_RAW / "kaggle_prepared"))
    a = sub.add_parser("analyze")
    a.add_argument("files", nargs="+")
    sub.add_parser("evaluate")
    sub.add_parser("evaluate-real")
    sub.add_parser("evaluate-music")
    sub.add_parser("generate-music")
    sub.add_parser("compare-sentiment")
    sub.add_parser("all")
    args = p.parse_args()
    C.set_outputs(args.out)
    if args.roles:
        C.ROLE_RULE = args.roles
    {"generate": cmd_generate, "prepare": cmd_prepare, "train": cmd_train, "analyze": cmd_analyze,
     "evaluate": cmd_evaluate, "evaluate-real": cmd_evaluate_real, "evaluate-music": cmd_evaluate_music,
     "generate-music": cmd_generate_music, "compare-sentiment": cmd_compare_sentiment, "all": cmd_all}[args.cmd](args)


if __name__ == "__main__":
    main()
