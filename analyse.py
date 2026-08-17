"""Bureau d'Analyse Terrestre - analyse des relevés de la sonde Klaxo-3.

Ce script se relance de bout en bout sur une machine neuve : il télécharge
le CSV s'il est absent, puis exécute chaque phase dans l'ordre.
"""

import csv
import os
import urllib.request
from datetime import datetime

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


# Champs à convertir en nombre, et champs à convertir en date (avec leur
# format d'origine tel qu'écrit dans le fichier).
CHAMPS_NUMERIQUES = ["duration_seconds", "latitude", "longitude"]
CHAMPS_DATES = {"datetime": "%m/%d/%Y %H:%M", "date_posted": "%m/%d/%Y"}


def phase2_rien_nest_du_bon_type(lignes):
    """Convertit chaque champ dans son vrai type, sans supprimer de ligne.

    On convertit valeur par valeur avec un try/except explicite, plutôt que
    de laisser pandas deviner le type de chaque colonne : avec l'inférence
    automatique, une seule valeur corrompue (ex. la latitude "33q.200088")
    suffit à faire passer toute la colonne en texte, en silence. Ici, une
    valeur qui résiste devient None : la ligne reste dans le jeu de
    données, seul le champ fautif est marqué comme manquant.
    """
    anomalies = {champ: [] for champ in CHAMPS_NUMERIQUES + list(CHAMPS_DATES)}
    enregistrements = []

    for ligne in lignes:
        d = dict(zip(COLUMNS, ligne))

        for champ in CHAMPS_NUMERIQUES:
            brut = d[champ]
            try:
                d[champ] = float(brut)
            except ValueError:
                anomalies[champ].append(brut)
                d[champ] = None

        for champ, format_date in CHAMPS_DATES.items():
            brut = d[champ]
            try:
                d[champ] = datetime.strptime(brut, format_date)
            except ValueError:
                anomalies[champ].append(brut)
                d[champ] = None

        enregistrements.append(d)

    print("\n=== Phase 2 : rien n'est du bon type ===")
    print(
        f"Lignes en entrée : {len(lignes)} -> lignes en sortie : "
        f"{len(enregistrements)} (aucune supprimée)"
    )
    for champ, valeurs in anomalies.items():
        print(
            f"{champ:18s} : {len(valeurs)} valeur(s) résistée(s) "
            f"à la conversion, ex: {valeurs[:4]}"
        )

    return enregistrements, anomalies


# Convention repérée dans les commentaires : les notes ajoutées par les
# éditeurs du site (NUFORC) sont encadrées de doubles parenthèses, ex.
# "((NUFORC Note: Possible hoax?? PD))" ou "((HOAX??))".
MOT_CLE_CANULAR = "hoax"


def phase3_trier_les_canulars(enregistrements):
    """Fabrique une étiquette canular : absente du fichier, on la déduit
    du champ comments (présence du mot-clé MOT_CLE_CANULAR).
    """
    for d in enregistrements:
        d["canular"] = MOT_CLE_CANULAR in d["comments"].lower()

    total = len(enregistrements)
    n_canulars = sum(d["canular"] for d in enregistrements)

    print("\n=== Phase 3 : le Conseil veut trier les canulars ===")
    print(f'Règle : "{MOT_CLE_CANULAR}" présent dans comments (insensible à la casse)')
    print(f"Canulars détectés : {n_canulars} / {total} ({100 * n_canulars / total:.2f} %)")

    return enregistrements


if __name__ == "__main__":
    chemin = telecharger_si_absent()
    lignes_ok, lignes_ko = phase1_ouvrir_la_caisse(chemin)
    enregistrements, anomalies_phase2 = phase2_rien_nest_du_bon_type(lignes_ok)
    enregistrements = phase3_trier_les_canulars(enregistrements)
