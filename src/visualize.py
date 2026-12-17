"""Figures du projet (matplotlib, PNG) : une figure par appel + figures du corpus."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

import config as C

AGENT, CLIENT, OVERLAP = "#257de0", "#f47230", "#6a4ce2"
GRID, TEXT2 = "#e3e3e3", "#666666"
CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"]
CLUSTER_MARKERS = ["o", "s", "^", "D", "v"]

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False,
})


def _segments_bar(ax, segs, y, color, label):
    ax.broken_barh([(s, e - s) for s, e in segs], (y - 0.35, 0.7), facecolors=color, label=label)


def plot_call(call, cf, kpis, pred, out_dir=None):
    out_dir = out_dir or C.FIGURES / "appels"
    out_dir.mkdir(parents=True, exist_ok=True)
    a, c = cf.channels["agent"], cf.channels["client"]
    t = cf.times
    fig, axes = plt.subplots(4, 1, figsize=(12, 9.5), sharex=False,
                             gridspec_kw={"height_ratios": [1.3, 1.6, 0.8, 1.2]})
    fig.suptitle(f"{cf.name}  —  dynamique reconnue : {pred['dynamique']} "
                 f"({100 * pred['confiance']:.0f} %)", fontsize=11, fontweight="bold", x=0.01, ha="left")

    # 1) Forme d'onde (sous-échantillonnée)
    ax = axes[0]
    step = max(1, call.sr // 400)
    if "agent" in call.raw_channels:
        ya, yc = call.raw_channels["agent"][::step], call.raw_channels["client"][::step]
        tt = np.arange(len(ya)) * step / call.sr
        ax.plot(tt, ya, color=AGENT, lw=0.4, label="Agent (canal G)")
        ax.plot(tt, -np.abs(yc), color=CLIENT, lw=0.4, label="Client (canal D, inversé)")
    else:
        ym = call.raw_channels["mix"][::step]
        tt = np.arange(len(ym)) * step / call.sr
        ax.plot(tt, ym, color=TEXT2, lw=0.4, label="Mix mono")
    ax.set_title("1. Signal après prétraitement")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="upper right", ncol=2)

    # 2) Énergie + seuil VAD (affichage borné à -90 dB : les pistes InfoBay contiennent des
    #    zéros exacts, soit -200 dB, ce qui écraserait l'axe ; les calculs ne sont pas bornés)
    ax = axes[1]
    FLOOR = -90.0
    clip = lambda v: np.maximum(v, FLOOR)
    if cf.mode == "stereo":
        ax.plot(t, clip(a.energy_db), color=AGENT, lw=0.3, alpha=0.35)
        ax.plot(t, clip(c.energy_db), color=CLIENT, lw=0.3, alpha=0.35)
        ax.plot(t, clip(a.energy_smooth_db), color=AGENT, lw=2, label="Énergie agent (moy. 1 s)")
        ax.plot(t, clip(c.energy_smooth_db), color=CLIENT, lw=2, label="Énergie client (moy. 1 s)")
        ax.axhline(a.threshold_db, color=AGENT, ls="--", lw=1, label=f"Seuil VAD agent ({a.threshold_db:.0f} dB)")
        ax.axhline(c.threshold_db, color=CLIENT, ls="--", lw=1, label=f"Seuil VAD client ({c.threshold_db:.0f} dB)")
    else:
        mix = cf.channels["mix"]
        ax.plot(t, clip(mix.energy_db), color=TEXT2, lw=0.3, alpha=0.4)
        ax.plot(t, clip(mix.energy_smooth_db), color="#191919", lw=2, label="Énergie du mix (moy. 1 s)")
        ax.axhline(mix.threshold_db, color="#191919", ls="--", lw=1, label=f"Seuil VAD ({mix.threshold_db:.0f} dB)")
    ax.set_title("2. Énergie RMS par trame (dB) et seuils de détection de parole")
    ax.set_ylabel("dB")
    lo = max(min(a.noise_floor_db, c.noise_floor_db) - 8, FLOOR - 2)
    ax.set_ylim(lo, max(a.energy_db.max(), c.energy_db.max()) + 14)
    ax.legend(loc="upper left", ncol=4, fontsize=8)

    # 3) Chronologie VAD
    ax = axes[2]
    _segments_bar(ax, a.segments, 2, AGENT, "Agent")
    _segments_bar(ax, c.segments, 1, CLIENT, "Client")
    ov = np.flatnonzero(np.diff(np.r_[0, (a.vad & c.vad).astype(int), 0]))
    _segments_bar(ax, [(ov[i] * cf.hop_s, ov[i + 1] * cf.hop_s) for i in range(0, len(ov), 2)],
                  0, OVERLAP, "Chevauchement")
    ax.set_yticks([0, 1, 2], ["Chevauch.", "Client", "Agent"])
    ax.set_title("3. Qui parle quand ? (sortie de la VAD lissée)")
    ax.grid(axis="y", visible=False)
    for ax_ in axes[:3]:
        ax_.set_xlim(0, cf.duration)
    axes[2].set_xlabel("Temps (s)")

    # 4) Énergie moyenne par tranche (courbes : c'est une évolution dans le temps)
    ax = axes[3]
    x = np.arange(C.N_TIME_SLICES)
    ax.plot(x, a.slice_energy_db, color=AGENT, lw=2, marker="o", ms=7, label="Agent")
    ax.plot(x, c.slice_energy_db, color=CLIENT, lw=2, marker="s", ms=7, label="Client")
    ok = np.isfinite(c.slice_energy_db)
    if ok.sum() >= 2:
        fit = np.polyfit(x[ok], c.slice_energy_db[ok], 1)
        ax.plot(x, np.polyval(fit, x), color=CLIENT, ls=":", lw=1.5, label="Tendance client")
    ax.set_xticks(x, [f"{10 * i}-{10 * (i + 1)} %" for i in x], fontsize=8)
    ax.set_ylabel("dB (voix seule)")
    ax.set_xlabel("Avancement de l'appel")
    ax.set_title(f"4. Évolution de l'énergie moyenne de la voix au cours de l'appel "
                 f"(pente client {kpis['client_energy_slope_db_min']:+.1f} dB/min)")
    lo4 = np.nanmin(np.r_[a.slice_energy_db, c.slice_energy_db])
    hi4 = np.nanmax(np.r_[a.slice_energy_db, c.slice_energy_db])
    ax.set_ylim(lo4 - 2, hi4 + 0.45 * (hi4 - lo4) + 2)    # place pour la légende en haut
    ax.legend(loc="upper left", ncol=3, fontsize=8)

    txt = (f"Parole {kpis['speech_pct']:.0f} %  |  Silence {kpis['silence_pct']:.0f} %  |  "
           f"Agent {kpis['agent_share_pct']:.0f} % / Client {100 - kpis['agent_share_pct']:.0f} % du temps de parole  |  "
           f"Plus long silence {kpis['max_silence_s']:.1f} s  |  Silences > 3 s : {kpis['n_long_silences']}  |  "
           f"Interruptions : {kpis['n_interruptions']}")
    fig.text(0.01, 0.005, txt, fontsize=9, color="#191919")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    path = out_dir / f"{cf.name}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_corpus(df, model):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    feats = model["features"]
    Xz = model["scaler"].transform(df[feats].fillna(0).to_numpy())
    pca = PCA(n_components=2).fit(Xz)
    P = pca.transform(Xz)
    cent = pca.transform(model["kmeans"].cluster_centers_)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.4, 1]})
    for k, name in enumerate(model["cluster_names"]):
        m = df["cluster"].to_numpy() == k
        ax1.scatter(P[m, 0], P[m, 1], s=55, color=CLUSTER_COLORS[k % 5], marker=CLUSTER_MARKERS[k % 5],
                    edgecolor="white", linewidth=1.5, label=f"{name} ({m.sum()})")
        ax1.scatter(*cent[k], s=180, marker="X", color=CLUSTER_COLORS[k % 5], edgecolor="#191919")
    ax1.set_title("Dynamiques d'appel découvertes (K-Means, projection ACP)")
    ax1.set_xlabel(f"Composante 1 ({100 * pca.explained_variance_ratio_[0]:.0f} % de variance)")
    ax1.set_ylabel(f"Composante 2 ({100 * pca.explained_variance_ratio_[1]:.0f} % de variance)")
    ax1.legend(loc="best", fontsize=8)

    ks = list(model["silhouettes"])
    vals = [model["silhouettes"][k] for k in ks]
    ax2.plot(ks, vals, color="#257de0", lw=2, marker="o", ms=8)
    for k in ks:
        if k not in model.get("k_valides", ks):
            ax2.annotate("groupe trop petit", (k, model["silhouettes"][k]), xytext=(0, 9),
                         textcoords="offset points", ha="center", fontsize=8, color=TEXT2)
    ax2.scatter([model["k"]], [model["silhouettes"][model["k"]]], s=160, facecolor="none",
                edgecolor="#191919", lw=1.5, zorder=3)
    ax2.annotate(f"k retenu = {model['k']}", (model["k"], model["silhouettes"][model["k"]]),
                 xytext=(10, -14), textcoords="offset points", fontsize=9)
    ax2.set_xticks(ks)
    ax2.set_xlabel("Nombre de groupes k")
    ax2.set_ylabel("Score de silhouette")
    ax2.set_title("Choix de k par le score de silhouette")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "corpus_dynamiques.png", dpi=120)
    plt.close(fig)

    show = [("speech_pct", "% de parole"), ("agent_share_pct", "Part de l'agent (%)"),
            ("max_silence_s", "Plus long silence (s)"), ("overlap_pct", "Chevauchement (%)"),
            ("turns_per_min", "Tours de parole / min"), ("client_energy_slope_db_min", "Pente énergie client (dB/min)")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    names = model["cluster_names"]
    for ax, (f, lab) in zip(axes.ravel(), show):
        data = [df.loc[df["cluster"] == k, f].to_numpy() for k in range(len(names))]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": "#191919"})
        for k, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(CLUSTER_COLORS[k % 5])
            patch.set_alpha(0.75)
        ax.set_xticks(range(1, len(names) + 1), [n.split(" (")[0].replace(" / ", "\n") for n in names], fontsize=7)
        ax.set_title(lab)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Indicateurs métiers par dynamique d'appel", fontweight="bold")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "corpus_kpi_par_dynamique.png", dpi=120)
    plt.close(fig)
