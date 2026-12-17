"""
Paramètres globaux du projet « Call Center Audio Analysis ».
Toutes les valeurs sont regroupées ici pour pouvoir les justifier et les ajuster
sans toucher au code des différentes étapes.
"""
from pathlib import Path

# --- Chemins -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"              # fichiers d'origine (Kaggle ou synthétiques)
DATA_PROCESSED = ROOT / "data" / "processed"  # canaux séparés et nettoyés
OUTPUTS = ROOT / "outputs" / "synthetic"   # changé par set_outputs() : un dossier par corpus
FIGURES = OUTPUTS / "figures"
REPORTS = OUTPUTS / "reports"
MODELS = OUTPUTS / "models"
CACHE = OUTPUTS / "cache"


def set_outputs(root):
    """Range figures, rapports, modèle et cache dans `root` (ex. outputs/kaggle)."""
    global OUTPUTS, FIGURES, REPORTS, MODELS, CACHE
    OUTPUTS = Path(root) if Path(root).is_absolute() else ROOT / root
    FIGURES, REPORTS = OUTPUTS / "figures", OUTPUTS / "reports"
    MODELS, CACHE = OUTPUTS / "models", OUTPUTS / "cache"

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")

PIPELINE_VERSION = "2026-12-04"   # à changer quand le calcul des KPI change (invalide le cache)

# --- Étape 1 : prétraitement ---------------------------------------------------
TARGET_SR = 8_000           # 8 kHz : fréquence de la téléphonie (bande utile 300-3400 Hz).
                            # Les appels réels Kaggle sont tous en 8 kHz ; inutile de suréchantillonner.
HIGHPASS_CUTOFF_HZ = 80     # supprime le ronflement secteur et les bruits très graves
PREEMPHASIS = 0.97          # renforce les hautes fréquences (consonnes)
AGENT_CHANNEL = 0           # en stéréo : canal gauche = agent, canal droit = client
# Quand les rôles ne sont pas connus (mono, pistes InfoBay) : qui est l'agent ?
#   "most"  : le locuteur qui parle le plus (l'agent explique, guide la procédure)
#   "first" : le locuteur qui parle en premier (vrai pour un appel ENTRANT uniquement)
# Sur les appels réels, beaucoup d'appels sont SORTANTS (le client dit « Allô ? » en premier),
# donc "most" est la règle par défaut. Les appels synthétiques utilisent "first".
ROLE_RULE = "most"
CLIENT_CHANNEL = 1
FAKE_STEREO_CORR = 0.98     # au-delà, les deux canaux sont identiques -> on traite en mono

# --- Étape 2 : extraction de caractéristiques -------------------------------------
FRAME_MS = 25               # longueur d'une trame d'analyse (parole ~ stationnaire sur 20-30 ms)
HOP_MS = 10                 # pas entre deux trames -> 100 trames par seconde
VAD_MARGIN_DB = 9.0         # seuil = plancher de bruit + marge
VAD_MIN_SPEECH_S = 0.20     # un segment de parole plus court est considéré comme du bruit
VAD_MIN_SILENCE_S = 0.30    # une pause plus courte est fusionnée avec la parole (respiration)
# Filtres « ce n'est pas de la voix » (Scheirer & Slaney, 1997) :
VAD_FLATNESS_MAX = 0.30     # planéité spectrale > 0,30 = bruit large bande (souffle, grésillement)
VAD_MUSIC_FILTER = True     # rejette la musique d'attente :
VAD_FLUX_MIN = 0.25         #   flux spectral médian < 0,25 sur un bloc de 1 s = son tenu (musique,
                            #   tonalité). Mesuré : musique 0,14-0,21 ; parole réelle >= 0,34.
VAD_MUSIC_BLOCK_S = 1.0
ENERGY_SMOOTH_S = 1.0       # fenêtre de la moyenne glissante de l'énergie
N_TIME_SLICES = 10          # l'appel est découpé en 10 tranches pour suivre l'énergie moyenne
N_MFCC = 13                 # utilisés seulement pour la diarisation simplifiée en mono

# --- Étape 3 / 4 : indicateurs métiers ----------------------------------------------
LONG_SILENCE_S = 3.0        # « dead air » : silence commun aux deux interlocuteurs > 3 s
K_RANGE = (2, 3, 4, 5)      # nombres de clusters testés pour les dynamiques d'appel
RANDOM_STATE = 42
