"""
Compteur de doigts + reconnaissance de gestes + mini-jeu Pierre-Feuille-Ciseaux
================================================================================
Utilise la Tasks API de MediaPipe (HandLandmarker) pour détecter la main
et OpenCV pour afficher un flux vidéo avec une interface stylée.

Installation (idéalement dans un venv Python 3.11 ou 3.12) :
    pip install opencv-python mediapipe

Modèle requis dans le même dossier ("hand_landmarker.task") :
    Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "hand_landmarker.task"

Touches :
    q       quitter
    j       activer / désactiver le mode jeu (Pierre-Feuille-Ciseaux)
    ESPACE  lancer une manche (en mode jeu)
    r       réinitialiser le score
    d       activer / désactiver le mode dessin
    1-6     changer de couleur (mode dessin)
    ]  [    augmenter / diminuer l'épaisseur du trait (mode dessin)
    g       activer / désactiver la gomme (mode dessin)
    c       effacer le dessin (mode dessin)
    s       sauvegarder le dessin en PNG (mode dessin)
"""

import os
import random
import time
from collections import deque, Counter

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# ------------------------------------------------------------------ #
# Palette de couleurs (BGR, style "glassmorphism" sombre)
# ------------------------------------------------------------------ #
COULEUR_FOND = (35, 25, 20)
COULEUR_ACCENT = (60, 220, 255)      # orange/jaune vif
COULEUR_ACCENT_2 = (255, 180, 60)    # bleu ciel
COULEUR_VERT = (120, 230, 130)
COULEUR_ROUGE = (90, 90, 235)
COULEUR_BLANC = (245, 245, 245)
COULEUR_SQUELETTE = (200, 200, 200)

BOUT_DOIGTS = [4, 8, 12, 16, 20]  # pouce, index, majeur, annulaire, auriculaire


# ------------------------------------------------------------------ #
# Détection des doigts / gestes
# ------------------------------------------------------------------ #
def etat_doigts(landmarks, main_gauche: bool) -> list:
    """Retourne [pouce, index, majeur, annulaire, auriculaire] (bool)."""
    doigts_leves = []

    if main_gauche:
        doigts_leves.append(landmarks[4].x > landmarks[3].x)
    else:
        doigts_leves.append(landmarks[4].x < landmarks[3].x)

    for id_doigt in range(1, 5):
        bout = BOUT_DOIGTS[id_doigt]
        doigts_leves.append(landmarks[bout].y < landmarks[bout - 2].y)

    return doigts_leves


def distance(a, b) -> float:
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def reconnaitre_geste(doigts_leves: list, landmarks) -> str:
    pouce, index, majeur, annulaire, auriculaire = doigts_leves
    nb_leves = sum(doigts_leves)

    if distance(landmarks[4], landmarks[8]) < 0.06 and majeur and annulaire and auriculaire:
        return "OK"
    if nb_leves == 0:
        return "Poing ferme"
    if nb_leves == 5:
        return "Main ouverte"
    if pouce and not (index or majeur or annulaire or auriculaire):
        if landmarks[4].y < landmarks[2].y - 0.05:
            return "Pouce leve"
        if landmarks[4].y > landmarks[2].y + 0.05:
            return "Pouce baisse"
        return "Pouce"
    if index and majeur and not annulaire and not auriculaire and not pouce:
        return "Victoire"
    if index and auriculaire and not majeur and not annulaire and not pouce:
        return "Rock"
    if index and not (pouce or majeur or annulaire or auriculaire):
        return "Un doigt"
    return ""


# Historique des gestes par main ("Left"/"Right" cote camera) pour lisser
# les detections et eviter les faux positifs qui clignotent.
HISTORIQUE_GESTES = {"Left": deque(maxlen=6), "Right": deque(maxlen=6)}


def geste_stabilise(label: str, geste_brut: str) -> str:
    """Renvoie le geste le plus frequent sur les dernieres frames pour
    cette main, afin d'eviter les flickers dus au bruit de detection."""
    historique = HISTORIQUE_GESTES.setdefault(label, deque(maxlen=6))
    historique.append(geste_brut)
    non_vides = [g for g in historique if g]
    if not non_vides:
        return ""
    return Counter(non_vides).most_common(1)[0][0]


GESTE_VERS_COUP = {
    "Poing ferme": "Pierre",
    "Main ouverte": "Feuille",
    "Victoire": "Ciseaux",
}


def determiner_vainqueur(coup_joueur, coup_ia) -> str:
    """Retourne 'joueur', 'ia' ou 'egalite'."""
    if coup_joueur == coup_ia:
        return "egalite"
    gagnant = {
        ("Pierre", "Ciseaux"): "joueur",
        ("Ciseaux", "Feuille"): "joueur",
        ("Feuille", "Pierre"): "joueur",
    }
    return gagnant.get((coup_joueur, coup_ia), "ia")


# ------------------------------------------------------------------ #
# Dessin
# ------------------------------------------------------------------ #
def dessiner_main(image, landmarks):
    h, w = image.shape[:2]
    connexions = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]
    points_px = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for a, b in connexions:
        cv2.line(image, points_px[a], points_px[b], COULEUR_SQUELETTE, 2, cv2.LINE_AA)
    for x, y in points_px:
        cv2.circle(image, (x, y), 5, COULEUR_ACCENT, -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), 5, (30, 30, 30), 1, cv2.LINE_AA)


def panneau_transparent(image, x1, y1, x2, y2, couleur, alpha=0.55):
    """Dessine un rectangle semi-transparent avec coins légèrement arrondis."""
    overlay = image.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), couleur, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    cv2.rectangle(image, (x1, y1), (x2, y2), COULEUR_ACCENT, 1, cv2.LINE_AA)


def texte_centre(image, texte, cx, y, echelle, couleur, epaisseur=2):
    (tw, th), _ = cv2.getTextSize(texte, cv2.FONT_HERSHEY_DUPLEX, echelle, epaisseur)
    cv2.putText(
        image, texte, (int(cx - tw / 2), y), cv2.FONT_HERSHEY_DUPLEX,
        echelle, couleur, epaisseur, cv2.LINE_AA,
    )


def dessiner_hud_normal(image, total_doigts):
    h, w = image.shape[:2]
    panneau_transparent(image, 15, 15, 230, 110, COULEUR_FOND, alpha=0.6)
    cv2.putText(image, "DOIGTS", (30, 42), cv2.FONT_HERSHEY_DUPLEX, 0.6, COULEUR_ACCENT_2, 1, cv2.LINE_AA)
    cv2.putText(image, str(total_doigts), (30, 95), cv2.FONT_HERSHEY_DUPLEX, 2.0, COULEUR_VERT, 3, cv2.LINE_AA)

    panneau_transparent(image, w - 230, 15, w - 15, 60, COULEUR_FOND, alpha=0.55)
    cv2.putText(image, "'j' = mode jeu", (w - 218, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COULEUR_BLANC, 1, cv2.LINE_AA)


# ------------------------------------------------------------------ #
# Mode jeu : Pierre - Feuille - Ciseaux
# ------------------------------------------------------------------ #
class JeuPFC:
    def __init__(self):
        self.actif = False
        self.etat = "attente"          # attente | compte | resultat
        self.debut_etat = 0.0
        self.coup_ia = None
        self.coup_joueur = None
        self.vainqueur = None
        self.score_joueur = 0
        self.score_ia = 0
        self.duree_compte = 2.4  # secondes, 3-2-1 puis capture
        self.duree_resultat = 2.5

    def toggle(self):
        self.actif = not self.actif
        self.etat = "attente"

    def reset_score(self):
        self.score_joueur = 0
        self.score_ia = 0

    def lancer_manche(self):
        if self.etat == "attente":
            self.etat = "compte"
            self.debut_etat = time.time()

    def maj(self, gestes_detectes: list):
        """gestes_detectes : liste des noms de gestes vus à l'instant t."""
        if self.etat == "compte":
            ecoule = time.time() - self.debut_etat
            if ecoule >= self.duree_compte:
                # Capture du geste du joueur au moment du "Show!"
                coup = None
                for g in gestes_detectes:
                    if g in GESTE_VERS_COUP:
                        coup = GESTE_VERS_COUP[g]
                        break
                self.coup_joueur = coup
                self.coup_ia = random.choice(["Pierre", "Feuille", "Ciseaux"])
                if coup is None:
                    self.vainqueur = "invalide"
                else:
                    self.vainqueur = determiner_vainqueur(coup, self.coup_ia)
                    if self.vainqueur == "joueur":
                        self.score_joueur += 1
                    elif self.vainqueur == "ia":
                        self.score_ia += 1
                self.etat = "resultat"
                self.debut_etat = time.time()
        elif self.etat == "resultat":
            if time.time() - self.debut_etat >= self.duree_resultat:
                self.etat = "attente"

    def dessiner(self, image):
        h, w = image.shape[:2]
        panneau_transparent(image, 15, 15, 340, 90, COULEUR_FOND, alpha=0.6)
        cv2.putText(
            image, f"Score  Toi {self.score_joueur} - {self.score_ia} IA",
            (30, 58), cv2.FONT_HERSHEY_DUPLEX, 0.75, COULEUR_ACCENT, 2, cv2.LINE_AA,
        )

        if self.etat == "attente":
            panneau_transparent(image, 0, h - 70, w, h, COULEUR_FOND, alpha=0.6)
            texte_centre(image, "ESPACE pour jouer  |  Pierre / Feuille / Victoire=Ciseaux",
                         w // 2, h - 28, 0.65, COULEUR_BLANC, 1)

        elif self.etat == "compte":
            ecoule = time.time() - self.debut_etat
            paliers = [(0.0, "3"), (0.8, "2"), (1.6, "1"), (2.2, "GO !")]
            chiffre = "3"
            for seuil, val in paliers:
                if ecoule >= seuil:
                    chiffre = val
            panneau_transparent(image, w // 2 - 90, h // 2 - 90, w // 2 + 90, h // 2 + 90, COULEUR_FOND, alpha=0.5)
            couleur = COULEUR_ACCENT if chiffre != "GO !" else COULEUR_VERT
            texte_centre(image, chiffre, w // 2, h // 2 + 30, 3.2, couleur, 6)

        elif self.etat == "resultat":
            panneau_transparent(image, w // 2 - 260, h // 2 - 90, w // 2 + 260, h // 2 + 90, COULEUR_FOND, alpha=0.65)
            if self.vainqueur == "invalide":
                texte_centre(image, "Geste non reconnu !", w // 2, h // 2 - 10, 1.0, COULEUR_ROUGE, 2)
                texte_centre(image, "Montre Pierre, Feuille ou Ciseaux", w // 2, h // 2 + 30, 0.65, COULEUR_BLANC, 1)
            else:
                texte_centre(image, f"Toi: {self.coup_joueur}   |   IA: {self.coup_ia}",
                              w // 2, h // 2 - 15, 0.95, COULEUR_BLANC, 2)
                if self.vainqueur == "joueur":
                    texte_centre(image, "Tu gagnes !", w // 2, h // 2 + 35, 1.3, COULEUR_VERT, 3)
                elif self.vainqueur == "ia":
                    texte_centre(image, "L'IA gagne !", w // 2, h // 2 + 35, 1.3, COULEUR_ROUGE, 3)
                else:
                    texte_centre(image, "Egalite", w // 2, h // 2 + 35, 1.3, COULEUR_ACCENT_2, 3)


# ------------------------------------------------------------------ #
# Mode dessin : suivre le bout de l'index pour dessiner à l'écran
# ------------------------------------------------------------------ #
class ModeDessin:
    PALETTE = [
        ("Blanc", (245, 245, 245)),
        ("Rouge", (70, 70, 235)),
        ("Vert", (120, 230, 130)),
        ("Bleu", (235, 150, 60)),
        ("Jaune", (60, 220, 255)),
        ("Rose", (200, 100, 230)),
    ]

    def __init__(self):
        self.actif = False
        self.canvas = None
        self.point_precedent = None
        self.point_lisse = None
        self.index_couleur = 4  # jaune par defaut
        self.epaisseur = 6
        self.gomme = False
        self.alpha_lissage = 0.5  # 1.0 = pas de lissage, plus petit = plus lisse mais plus de latence

    def toggle(self, taille_image=None):
        self.actif = not self.actif
        self.point_precedent = None
        self.point_lisse = None
        if self.actif and self.canvas is None and taille_image is not None:
            self.canvas = np.zeros(taille_image, dtype=np.uint8)

    def toggle_gomme(self):
        self.gomme = not self.gomme

    def couleur_actuelle(self):
        if self.gomme:
            return (0, 0, 0)
        return self.PALETTE[self.index_couleur][1]

    def epaisseur_actuelle(self):
        return self.epaisseur * 4 if self.gomme else self.epaisseur

    def choisir_couleur(self, i: int):
        if 0 <= i < len(self.PALETTE):
            self.index_couleur = i
            self.gomme = False

    def changer_epaisseur(self, delta: int):
        self.epaisseur = max(2, min(30, self.epaisseur + delta))

    def effacer(self):
        if self.canvas is not None:
            self.canvas[:] = 0

    def sauvegarder(self, image_composite) -> str:
        dossier = os.path.dirname(os.path.abspath(__file__))
        nom = f"dessin_{time.strftime('%Y%m%d_%H%M%S')}.png"
        chemin = os.path.join(dossier, nom)
        cv2.imwrite(chemin, image_composite)
        return chemin

    def _lisser(self, point_actuel):
        """Moyenne mobile exponentielle pour reduire les tremblements
        du point suivi (jitter de detection)."""
        if self.point_lisse is None:
            self.point_lisse = point_actuel
        else:
            a = self.alpha_lissage
            self.point_lisse = (
                int(a * point_actuel[0] + (1 - a) * self.point_lisse[0]),
                int(a * point_actuel[1] + (1 - a) * self.point_lisse[1]),
            )
        return self.point_lisse

    def maj(self, hands_info):
        """hands_info : liste de tuples (geste, landmarks, w, h)."""
        if self.canvas is None:
            return

        point_actuel = None
        for geste, landmarks, w, h in hands_info:
            if geste == "Un doigt":
                point_brut = (int(landmarks[8].x * w), int(landmarks[8].y * h))
                point_actuel = self._lisser(point_brut)
                break

        if point_actuel is not None:
            if self.point_precedent is not None:
                cv2.line(
                    self.canvas, self.point_precedent, point_actuel,
                    self.couleur_actuelle(), self.epaisseur_actuelle(), cv2.LINE_AA,
                )
            else:
                cv2.circle(
                    self.canvas, point_actuel, self.epaisseur_actuelle() // 2,
                    self.couleur_actuelle(), -1, cv2.LINE_AA,
                )
            self.point_precedent = point_actuel
        else:
            self.point_precedent = None
            self.point_lisse = None

    def appliquer(self, image):
        """Fusionne le canvas de dessin par-dessus l'image caméra."""
        if self.canvas is None:
            return
        masque = np.any(self.canvas != 0, axis=2)
        image[masque] = self.canvas[masque]

    def dessiner_hud(self, image):
        h, w = image.shape[:2]
        panneau_transparent(image, 15, 15, 300, 60, COULEUR_FOND, alpha=0.6)
        titre = "MODE DESSIN - GOMME ACTIVE" if self.gomme else "MODE DESSIN - pointe avec l'index"
        couleur_titre = COULEUR_ROUGE if self.gomme else COULEUR_ACCENT
        cv2.putText(
            image, titre, (28, 42),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, couleur_titre, 1, cv2.LINE_AA,
        )

        # Palette de couleurs en bas a gauche
        depart_x, y = 20, h - 45
        for i, (nom, couleur) in enumerate(self.PALETTE):
            cx = depart_x + i * 40
            rayon = 14 if (i == self.index_couleur and not self.gomme) else 11
            cv2.circle(image, (cx, y), rayon, couleur, -1, cv2.LINE_AA)
            if i == self.index_couleur and not self.gomme:
                cv2.circle(image, (cx, y), rayon + 3, COULEUR_BLANC, 2, cv2.LINE_AA)

        # Icone gomme apres la palette
        gomme_x = depart_x + len(self.PALETTE) * 40 + 15
        cv2.rectangle(image, (gomme_x - 14, y - 14), (gomme_x + 14, y + 14), (200, 200, 200), -1, cv2.LINE_AA)
        cv2.putText(image, "G", (gomme_x - 7, y + 6), cv2.FONT_HERSHEY_DUPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
        if self.gomme:
            cv2.rectangle(image, (gomme_x - 17, y - 17), (gomme_x + 17, y + 17), COULEUR_ROUGE, 2, cv2.LINE_AA)

        panneau_transparent(image, w - 300, h - 65, w - 15, h - 15, COULEUR_FOND, alpha=0.55)
        cv2.putText(
            image, "1-6 couleur  ][ taille  g gomme  c effacer  s sauver",
            (w - 290, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COULEUR_BLANC, 1, cv2.LINE_AA,
        )




# ------------------------------------------------------------------ #
# Boucle principale
# ------------------------------------------------------------------ #
def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Modele introuvable : {MODEL_PATH}")
        print("Telecharge-le avec :")
        print(
            '  Invoke-WebRequest -Uri '
            '"https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" '
            '-OutFile "hand_landmarker.task"'
        )
        return

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Impossible d'acceder a la camera.")
        return

    jeu = JeuPFC()
    dessin = ModeDessin()

    while True:
        succes, image = cap.read()
        if not succes:
            print("Erreur de lecture de la camera.")
            break

        image = cv2.flip(image, 1)
        h, w = image.shape[:2]
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

        timestamp_ms = int(time.time() * 1000)
        resultat = detector.detect_for_video(mp_image, timestamp_ms)

        total_doigts = 0
        gestes_detectes = []
        hands_info = []

        if resultat.hand_landmarks:
            for landmarks, handedness in zip(resultat.hand_landmarks, resultat.handedness):
                label = handedness[0].category_name
                main_gauche = label == "Right"  # inverse a cause du flip

                doigts_leves = etat_doigts(landmarks, main_gauche)
                total_doigts += sum(doigts_leves)
                dessiner_main(image, landmarks)

                geste_brut = reconnaitre_geste(doigts_leves, landmarks)
                geste = geste_stabilise(label, geste_brut)
                if geste:
                    gestes_detectes.append(geste)
                    hands_info.append((geste, landmarks, w, h))
                    if not jeu.actif and not dessin.actif:
                        poignet_x = int(landmarks[0].x * w)
                        poignet_y = int(landmarks[0].y * h)
                        cv2.putText(
                            image, geste, (max(0, poignet_x - 60), max(20, poignet_y + 40)),
                            cv2.FONT_HERSHEY_DUPLEX, 0.8, COULEUR_ACCENT, 2, cv2.LINE_AA,
                        )

        if dessin.actif:
            dessin.maj(hands_info)
            dessin.appliquer(image)
            dessin.dessiner_hud(image)
        elif jeu.actif:
            jeu.maj(gestes_detectes)
            jeu.dessiner(image)
        else:
            dessiner_hud_normal(image, total_doigts)

        cv2.imshow("Compteur de doigts - q: quitter | j: jeu | d: dessin", image)

        touche = cv2.waitKey(1) & 0xFF
        if touche == ord("q"):
            break
        elif touche == ord("j"):
            if not jeu.actif:
                dessin.actif = False
            jeu.toggle()
        elif touche == ord("d"):
            if not dessin.actif:
                jeu.etat = "attente"
                jeu.actif = False
            dessin.toggle(taille_image=image.shape)
        elif touche == ord("r"):
            jeu.reset_score()
        elif touche == ord("c"):
            dessin.effacer()
        elif touche == ord("g") and dessin.actif:
            dessin.toggle_gomme()
        elif touche == ord("s") and dessin.actif:
            chemin = dessin.sauvegarder(image)
            print(f"Dessin sauvegarde : {chemin}")
        elif touche == ord("]"):
            dessin.changer_epaisseur(2)
        elif touche == ord("["):
            dessin.changer_epaisseur(-2)
        elif ord("1") <= touche <= ord("6"):
            dessin.choisir_couleur(touche - ord("1"))
        elif touche == 32:  # ESPACE
            if jeu.actif:
                jeu.lancer_manche()

    detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
