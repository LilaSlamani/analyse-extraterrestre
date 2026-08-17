"""Bureau d'Analyse Terrestre - analyse des relevés de la sonde Klaxo-3.

Ce script se relance de bout en bout sur une machine neuve : il télécharge
le CSV s'il est absent, puis exécute chaque phase dans l'ordre.
"""

import csv
import os
import urllib.request

# Le lien donné dans le sujet pointe vers un fichier qui n'existe plus sur
# GitHub ("ufo-completegeocoded" sans tiret). Corrigé ici avec le vrai nom
# de fichier du dépôt planetsig/ufo-reports, sinon le script ne tourne pas
# tout seul sur une machine neuve.
DATA_URL = (
    "https://raw.githubusercontent.com/planetsig/ufo-reports/master/"
    "csv-data/ufo-complete-geocoded-time-standardized.csv"
)
DATA_PATH = "releves_klaxo3.csv"

# Les onze champs du manifeste, dans l'ordre donné par le sujet (le fichier
# brut n'a pas d'en-tête).
COLUMNS = [
    "datetime", "city", "state", "country", "shape",
    "duration_seconds", "duration_hours_min", "comments",
    "date_posted", "latitude", "longitude",
]
N_COLUMNS = len(COLUMNS)


def telecharger_si_absent(path=DATA_PATH, url=DATA_URL):
    """Récupère le CSV s'il n'est pas déjà présent à côté du script."""
    if not os.path.exists(path):
        print(f"Téléchargement de {url} ...")
        urllib.request.urlretrieve(url, path)
    return path


def phase1_ouvrir_la_caisse(path):
    """Fait entrer tout le fichier en mémoire sans rien perdre en silence.

    Le module csv gère les guillemets et les virgules à l'intérieur des
    commentaires : une "ligne" ici est un enregistrement CSV, pas juste une
    ligne physique de texte. Chaque enregistrement est rangé dans une des
    deux listes (chargé ou mis de côté) : rien n'est jeté.
    """
    lignes_chargees = []
    lignes_de_cote = []

    with open(path, "r", encoding="utf-8", newline="") as f:
        lecteur = csv.reader(f)
        for ligne in lecteur:
            if len(ligne) == N_COLUMNS:
                lignes_chargees.append(ligne)
            else:
                # Un nombre de champs différent de 11 veut dire qu'une
                # virgule en trop (ou en moins) a décalé toute la fin de la
                # ligne : on ne devine pas le réalignement, on met de côté.
                lignes_de_cote.append(ligne)

    total = len(lignes_chargees) + len(lignes_de_cote)

    print("=== Phase 1 : ouvrir la caisse ===")
    print(f"Lignes dans le fichier      : {total}")
    print(f"Lignes chargées (11 champs) : {len(lignes_chargees)}")
    print(f"Lignes mises de côté        : {len(lignes_de_cote)}")

    exemple = lignes_de_cote[0]
    print(
        f"\nExemple de ligne problématique "
        f"({len(exemple)} champs au lieu de {N_COLUMNS}):"
    )
    print(exemple)

    return lignes_chargees, lignes_de_cote


if __name__ == "__main__":
    chemin = telecharger_si_absent()
    lignes_ok, lignes_ko = phase1_ouvrir_la_caisse(chemin)
