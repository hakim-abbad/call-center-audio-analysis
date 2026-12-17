# Call Center Audio Analysis (Sujet 28)

Module Vision artificielle / Traitement du signal, EMSI Casablanca.
Binôme : **Abdelhakim Abbad El Andaloussi** et **Achraf El Khadrissi**.

Objectif : analyser automatiquement un enregistrement d'appel de centre de contact. On
détecte **qui parle et quand** (VAD), on suit **l'évolution de l'énergie de la voix**, on en
déduit des **indicateurs métiers** (pourcentage de parole, durée des silences, interruptions,
part de l'agent), puis on **reconnaît la dynamique de l'appel** (échange équilibré, longs
silences, agent dominant, tension du client).

## Pipeline

```
 fichier audio (.wav/.mp3)
        │
 ÉTAPE 1  Prétraitement ........ src/preprocessing.py
        │  stéréo → canal agent + canal client | mono → mix
        │  16 kHz, passe-haut 80 Hz, normalisation commune, pré-accentuation
        ▼
 ÉTAPE 2  Caractéristiques ..... src/features.py
        │  énergie RMS (trames 25 ms / pas 10 ms) → VAD à seuil adaptatif
        │  règle anti-diaphonie, filtres anti-bruit (planéité) et anti-musique (flux),
        │  lissage, énergie moyenne par tranche, pente
        │  (mono : diarisation MFCC + f0 + K-Means)
        ▼
 ÉTAPE 3  Apprentissage ........ src/learning.py
        │  KPI métiers par appel → profil de référence du corpus
        │  K-Means (k choisi par silhouette) → dynamiques d'appel nommées
        ▼
 ÉTAPE 4  Reconnaissance ....... src/recognition.py + src/visualize.py
           dynamique reconnue + confiance, alertes, rapport texte, figure
```

## Installation

```bash
pip install -r requirements.txt
```

Pour lire les `.mp3`, librosa a besoin de `ffmpeg` installé sur la machine.

## Données

Le dataset suggéré par le sujet (`hiteshsom/customer-support-audio-call-dataset`) a été **retiré de
Kaggle** (page introuvable, compte vide). Il est remplacé par deux sources réelles en téléphonie 8 kHz :

| Source | Contenu | Format | Rôle dans le projet |
|---|---|---|---|
| [Axon Labs — Call Center Speech Recognition Dataset](https://www.kaggle.com/datasets/axondata/call-center-speech-dataset) (CC BY-NC 4.0) | 11 appels réels en 7 langues (10 uniques : un audio est publié deux fois) + résumé et transcription horodatée par appel | mp3 mono 8 kHz | branche mono (diarisation) + validation de la VAD par les transcriptions |
| [InfoBay AI — call center audio dual channel](https://www.kaggle.com/datasets/infobayai/audio-call-center-englishunited-kingdom) (CC BY 4.0) : anglais, français, espagnol, hindi, russe | 15 appels réels, un fichier .wav par locuteur | wav 8 kHz, pistes alignées | branche stéréo (agent / client séparés) |

Les pistes InfoBay contiennent des zéros exacts quand le locuteur se tait : ce sont des pistes déjà
séparées par diarisation, pas des micros bruts. `python main.py prepare` les assemble en stéréo
(agent = piste qui parle le plus, client = autres pistes, pistes < 10 % du temps de parole ignorées).

Arborescence attendue des fichiers téléchargés :

```
data/raw/kaggle/axon/Call center data samples/<appel>/*.mp3 + *.docx
data/raw/kaggle/infobay/<langue>/Sample - 0X/SPEAKER_0Y.wav
```

## Utilisation

```bash
# Données réelles
python main.py prepare                                            # -> data/raw/kaggle_prepared/
python main.py --out outputs/kaggle train --data data/raw/kaggle_prepared
python main.py --out outputs/kaggle evaluate-real                 # VAD vs transcriptions Axon
python main.py --out outputs/kaggle compare-sentiment             # dynamiques vs sentiment client Axon
python main.py --out outputs/kaggle analyze data/raw/kaggle_prepared/axon/axon_EN_customer_support.wav

# Données synthétiques (vérité terrain exacte)
python main.py all                                                # -> outputs/synthetic/
python main.py evaluate-music                                     # effet des filtres anti-musique / anti-bruit

# Interface de démonstration
streamlit run app.py                                              # puis http://localhost:8501
```

Les KPI de chaque appel sont mis en cache (`outputs/<corpus>/cache/`) : relancer `train` ne recalcule
que les nouveaux fichiers. Le cache est invalidé automatiquement si les réglages de la VAD changent.
Ajouter une langue InfoBay : la dézipper dans `data/raw/kaggle/infobay/<langue>/`, puis relancer
`prepare` et `train`.

## Résultats

**Appels synthétiques** (30 stéréo dont 6 avec musique d'attente + 4 mono, vérité terrain exacte, 8 kHz) :

| Évaluation | Notre méthode | Méthode de base (`librosa.effects.split`) |
|---|---|---|
| VAD canal agent, F1 | 0,995 | 0,802 |
| VAD canal client, F1 | 0,993 | 0,879 |
| VAD mono, F1 | 0,992 | 0,914 |
| Diarisation mono (trames bien attribuées) | 99,6 % | — |
| Dynamiques retrouvées (indice de Rand ajusté) | 0,91 (33 appels sur 34) | — |

**Filtres anti-musique et anti-bruit** (6 appels avec mises en attente musicales et grésillement de ligne) :

| Mesure | Sans filtres | Avec filtres | Vérité |
|---|---|---|---|
| F1 de la VAD agent | 0,776 | 0,994 | — |
| Part de parole | 85,3 % | 65,3 % | 65,6 % |
| Plus long silence mesuré | 1,1 s | 10,2 s | attentes de 9,3 s en moyenne |

Sur les vrais appels InfoBay, ces filtres écartent une **tonalité pure à environ 450 Hz** (54 % de
l'énergie dans un seul pic, contre 13 % pour de la parole), présente 40 à 80 s par appel sur les
pistes agent et client. L'ancienne VAD la comptait comme de la parole simultanée, d'où de fausses
« interruptions » (ex. `infobay_english_02` : 54 interruptions avant, 12 après).

**Appels réels** (25 appels, 4 h 30 d'audio) :

- 51 silences de plus de 3 s détectés dans les 10 appels Axon : 98 % ne contiennent aucune prise
  de parole transcrite, contre 60 % pour des intervalles de même durée placés au hasard.
- 99,4 % des prises de parole transcrites tombent dans de la parole détectée : les filtres
  n'effacent pas de vraie voix.
- K-Means retient k = 3 (silhouette 0,25 : groupes peu séparés, à confirmer avec plus d'appels) :
  « Échange équilibré » (16), « Échange rapide, client très présent » (5), « Longs silences / mise
  en attente » (4 : attentes de 13 s à 143 s).
- Sentiment client des résumés Axon (7 résumés exploitables sur 10) : les clients décrits comme
  négatifs parlent un peu plus (part médiane 44 % contre 36 %) et ont de plus longues attentes
  (médiane 40 s contre 6 s). Trop peu d'appels pour conclure.

## Arborescence

```
main.py                 point d'entrée (commandes generate / train / analyze / evaluate / all)
src/config.py           tous les paramètres justifiés
src/synth_data.py       générateur d'appels de test avec vérité terrain
src/preprocessing.py    étape 1
src/features.py         étape 2
src/learning.py         étape 3
src/recognition.py      étape 4
src/visualize.py        figures
src/evaluation.py       métriques
data/raw/               audio d'origine
data/processed/         canaux séparés et nettoyés (un dossier par appel)
src/kaggle_adapter.py   préparation des données Kaggle (InfoBay -> stéréo, Axon -> wav + transcriptions)
app.py                  interface de démonstration (Streamlit)
data/raw/kaggle/        téléchargements Kaggle bruts
data/raw/kaggle_prepared/  appels prêts + manifest.csv
outputs/<corpus>/       synthetic ou kaggle :
    reports/            KPI du corpus, évaluations, rapport texte et JSON par appel
    figures/            figures du corpus et une figure par appel analysé
    models/             modèle K-Means + scaler + profil de référence
    cache/              KPI déjà calculés
```

## Répartition du travail

| Partie | Responsable |
|---|---|
| Étape 1 : prétraitement, séparation des canaux | Hakim |
| Préparation des données Kaggle (`kaggle_adapter.py`) | Hakim |
| Étape 2 : VAD, énergie, anti-diaphonie, diarisation mono | Hakim |
| Générateur d'appels de test + évaluation de la VAD | Hakim |
| Étape 3 : indicateurs métiers, profil de référence, K-Means | Achraf |
| Étape 4 : reconnaissance, alertes, rapport texte, figures | Achraf |
| Évaluation des dynamiques (indice de Rand ajusté) | Achraf |
| Validation sur appels réels par les transcriptions | Achraf |
| Filtres anti-musique / anti-bruit + scénario « attente musicale » | Hakim |
| Comparaison avec le sentiment client Axon | Achraf |
| Interface de démonstration (`app.py`) | Achraf |
| `config.py`, `main.py`, intégration, README | Commun |

## Limites connues

- En mono, on ne peut pas détecter les chevauchements de parole (un seul signal).
- La diarisation mono suppose deux locuteurs. Le rôle d'agent est donné à celui qui parle le plus
  (`--roles most`), car beaucoup d'appels réels sont sortants (le client répond « Allô ? » en premier).
- Corpus réel petit (19 appels) : les groupes K-Means sont indicatifs. Les appels mono et stéréo
  n'ont pas exactement les mêmes indicateurs (pas de chevauchement mesurable en mono).
- Les pistes InfoBay sont déjà diarisées par l'éditeur : la VAD y est plus facile que sur un vrai
  micro. Le rôle agent / client y est déduit (piste qui parle le plus).
- Les noms des dynamiques sont donnés par des règles sur les centroïdes : sur un
  nouveau corpus, il faut vérifier qu'ils restent pertinents en écoutant quelques appels.
- Le filtre anti-musique a été réglé sur une musique d'attente synthétique (accords tenus) et
  vérifié sur les tonalités réelles InfoBay. Une musique très rythmée (batterie, voix chantée)
  pourrait passer : un modèle pré-entraîné (Silero VAD) serait plus robuste.
