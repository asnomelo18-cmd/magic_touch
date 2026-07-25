# Compteur de doigts & reconnaissance de gestes 🖐️

Application Python qui utilise la webcam pour détecter une main en temps réel, compter les doigts levés, reconnaître des gestes, et propose un mini-jeu Pierre-Feuille-Ciseaux ainsi qu'un mode dessin piloté à l'index.

Construit avec **OpenCV** et la **Tasks API** de **MediaPipe** (`HandLandmarker`).

## ✨ Fonctionnalités

- **Comptage de doigts** en temps réel (jusqu'à 2 mains, donc de 0 à 10)
- **Reconnaissance de gestes** : poing fermé, main ouverte, pouce levé/baissé, victoire (✌️), rock (🤘), OK (👌), un doigt
- **Mode jeu — Pierre / Feuille / Ciseaux** contre l'ordinateur, avec compte à rebours animé et score
- **Mode dessin** : dessine à l'écran en pointant avec l'index, avec palette de couleurs, gomme, et lissage du tracé
- **Stabilisation des gestes** : les détections sont lissées sur plusieurs frames pour éviter les faux positifs qui clignotent
- Interface soignée avec panneaux semi-transparents et overlays animés

## 📦 Prérequis

- **Python 3.11 ou 3.12** (MediaPipe ne supporte pas encore les toutes dernières versions de Python — voir la section [Problèmes connus](#-problèmes-connus))
- Une webcam

## 🚀 Installation

```bash
# Cloner le dépôt
git clone https://github.com/<ton-compte>/<ton-repo>.git
cd <ton-repo>

# (Recommandé) Créer un environnement virtuel avec une version de Python supportée
py -3.12 -m venv venv
# Windows
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

# Installer les dépendances
pip install opencv-python mediapipe numpy
```

### Télécharger le modèle MediaPipe

Le script a besoin du fichier `hand_landmarker.task` à la racine du projet :

```bash
# Windows (PowerShell)
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "hand_landmarker.task"

# macOS / Linux
curl -L -o hand_landmarker.task "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
```

## ▶️ Utilisation

```bash
python compteur_doigts.py
```

## ⌨️ Contrôles

| Touche | Action |
|---|---|
| `q` | Quitter |
| `j` | Activer / désactiver le mode jeu (Pierre-Feuille-Ciseaux) |
| `ESPACE` | Lancer une manche (mode jeu) |
| `r` | Réinitialiser le score |
| `d` | Activer / désactiver le mode dessin |
| `1`–`6` | Changer de couleur (mode dessin) |
| `]` / `[` | Augmenter / diminuer l'épaisseur du trait (mode dessin) |
| `g` | Activer / désactiver la gomme (mode dessin) |
| `c` | Effacer tout le dessin (mode dessin) |
| `s` | Sauvegarder le dessin en PNG (mode dessin) |

## 🎮 Mode jeu — Pierre / Feuille / Ciseaux

1. Appuie sur `j` pour activer le mode jeu
2. Appuie sur `ESPACE` pour lancer le compte à rebours
3. Au moment du "GO !", montre ton geste :
   - **Poing fermé** = Pierre
   - **Main ouverte** = Feuille
   - **Victoire** (✌️) = Ciseaux
4. Le résultat de la manche et le score s'affichent à l'écran

## 🎨 Mode dessin

1. Appuie sur `d` pour activer le mode dessin
2. Lève **uniquement l'index** pour dessiner — change de geste pour lever le "stylo"
3. Choisis une couleur avec `1`–`6`, ajuste l'épaisseur avec `]` / `[`
4. Utilise `g` pour effacer localement (gomme) ou `c` pour tout effacer
5. Sauvegarde ton dessin avec `s`

## 🛠️ Stack technique

- [OpenCV](https://opencv.org/) — capture vidéo, dessin, interface
- [MediaPipe](https://ai.google.dev/edge/mediapipe) (Tasks API — `HandLandmarker`) — détection des landmarks de la main
- NumPy — manipulation des images / canvas

## ⚠️ Problèmes connus

- **`AttributeError: module 'mediapipe' has no attribute 'solutions'`** : l'ancienne API `mp.solutions` est dépréciée dans les versions récentes de MediaPipe. Ce projet utilise déjà la nouvelle Tasks API (`mediapipe.tasks.python.vision`), donc assure-toi d'avoir bien téléchargé `hand_landmarker.task`.
- MediaPipe ne supporte pas encore Python 3.13+/3.14 sur toutes les plateformes : utilise Python 3.11 ou 3.12 dans un environnement virtuel dédié si tu rencontres des soucis d'installation.

## 📄 Licence

Choisis la licence de ton choix (MIT recommandée pour un projet perso/démo) et ajoute un fichier `LICENSE` à la racine du dépôt.
