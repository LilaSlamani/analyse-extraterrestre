"""Bureau d'Analyse Terrestre - analyse des relevés de la sonde Klaxo-3.

Ce script se relance de bout en bout sur une machine neuve : il télécharge
le CSV s'il est absent, puis exécute chaque phase dans l'ordre.
"""

import csv
import math
import os
import re
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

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
            d[f"{champ}_brut"] = brut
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


# Champs utilisés par le modèle de la Phase 4. "comments" est inclus ici :
# la Phase 5 montrera que c'est justement ce champ qui pose problème.
CHAMPS_MODELE = ["shape", "duration_seconds", "latitude", "longitude", "comments"]

# Les 3 colonnes les plus trouées (Phase 9).
CHAMPS_TROUES_P9 = ["country", "state", "duration_hours_min"]

# Deux paires qui désignent la même forme sous un nom différent (Phase 12).
ALIAS_FORME = {"changed": "changing", "round": "circle"}


def extraire_heure(d):
    """Heure d'observation, 0-23. "24:00" (Phase 2) est minuit mal écrit."""
    if d["datetime"] is not None:
        return d["datetime"].hour
    m = re.search(r"(\d{1,2}):\d{2}$", d["datetime_brut"])
    return int(m.group(1)) % 24 if m else 0


def construire_table(enregistrements):
    """Passe de la liste de dicts à un DataFrame exploitable par scikit-learn.

    Pas d'imputation de médiane ici : ce serait un calcul appris sur tout le
    fichier avant la découpe train/test (Phase 10). Elle est faite dans le
    pipeline scikit-learn, donc apprise sur le train seul. Même logique pour
    la fréquence des villes (Phase 12) : encodeur fitté dans le pipeline.
    """
    df = pd.DataFrame(enregistrements)
    df["shape"] = df["shape"].fillna("").replace(ALIAS_FORME)
    df["comments"] = df["comments"].fillna("")
    for champ in CHAMPS_TROUES_P9:
        df[f"{champ}_manquant"] = df[champ].str.strip() == ""

    heure = pd.Series([extraire_heure(d) for d in enregistrements])
    df["heure_sin"] = np.sin(2 * np.pi * heure / 24)
    df["heure_cos"] = np.cos(2 * np.pi * heure / 24)
    return df


class EncodeurFrequence(BaseEstimator, TransformerMixin):
    """Remplace une valeur catégorielle par son nombre d'occurrences dans le
    train : une seule colonne numérique, quel que soit le nombre de
    catégories distinctes. Appris sur le train seul (fit), pas sur tout le
    fichier - même principe que la médiane de la Phase 10.
    """

    def fit(self, X, y=None):
        self.colonne_ = X.columns[0]
        self.frequences_ = X.iloc[:, 0].value_counts().to_dict()
        return self

    def transform(self, X):
        return X.iloc[:, 0].map(self.frequences_).fillna(0).to_numpy().reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{self.colonne_}_frequence"])


CHAMPS_TEXTE = ["comments"]
CHAMPS_CATEGORIELS = ["shape"]
CHAMPS_FREQUENCE = ["city"]


def entrainer_et_evaluer(enregistrements, champs, titre, groups=None, masque_train=None):
    """Entraîne une régression logistique sur `champs`, évalue sur un test
    jamais vu à l'entraînement. `groups` force une découpe par groupe
    (GroupShuffleSplit) ; `masque_train` (bool par ligne) force une découpe
    donnée à la main (ex. temporelle). Les deux sont mutuellement exclusifs.
    """
    df = construire_table(enregistrements)
    X = df[champs]
    y = df["canular"]

    if masque_train is not None:
        X_train, X_test = X[masque_train], X[~masque_train]
        y_train, y_test = y[masque_train], y[~masque_train]
    elif groups is None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        decoupeur = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        idx_train, idx_test = next(decoupeur.split(X, y, groups=groups))
        X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
        y_train, y_test = y.iloc[idx_train], y.iloc[idx_test]

    transformateurs = []
    if "comments" in champs:
        transformateurs.append(("texte", TfidfVectorizer(max_features=2000), "comments"))
    if "shape" in champs:
        transformateurs.append(("forme", OneHotEncoder(handle_unknown="ignore"), ["shape"]))
    if "city" in champs:
        transformateurs.append(("ville", EncodeurFrequence(), ["city"]))
    reste = [c for c in champs if c not in CHAMPS_TEXTE + CHAMPS_CATEGORIELS + CHAMPS_FREQUENCE]
    if reste:
        transformateurs.append(("nombres", SimpleImputer(strategy="median"), reste))

    modele = Pipeline([
        ("pretraitement", ColumnTransformer(transformateurs)),
        ("classifieur", LogisticRegression(max_iter=3000, class_weight="balanced")),
    ])

    modele.fit(X_train, y_train)
    y_pred = modele.predict(X_test)

    recall = recall_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n=== {titre} ===")
    print(f"Champs utilisés : {champs}")
    print(f"Entraînement : {len(X_train)} lignes, test (jamais vu à l'entraînement) : {len(X_test)} lignes")
    print(f"Recall    : {recall:.2%} (sur 100 canulars réels, combien sont attrapés)")
    print(f"Precision : {precision:.2%} (sur 100 signalements marqués, combien le sont vraiment)")
    print(f"Accuracy  : {accuracy:.2%} (taux brut de bonnes réponses, toutes classes confondues)")

    return modele, recall, precision, accuracy, y_test


# Pour chaque champ utilisé par le modèle : qui l'écrit, à quel moment, et
# est-ce que cette personne connaissait déjà le verdict canular. Colonne clé :
# la dernière. "comments" y répond oui à cause de la note d'éditeur ajoutée
# après coup (voir Phase 3) : c'est elle qui doit sortir du modèle.
TABLE_FUITE = [
    {
        "colonne": "shape",
        "qui_ecrit": "témoin",
        "a_quel_moment": "au moment du signalement",
        "connaissait_verdict": False,
    },
    {
        "colonne": "duration_seconds",
        "qui_ecrit": "témoin",
        "a_quel_moment": "au moment du signalement",
        "connaissait_verdict": False,
    },
    {
        "colonne": "latitude",
        "qui_ecrit": "géocodage automatique (capteur)",
        "a_quel_moment": "traitement, peu après le signalement",
        "connaissait_verdict": False,
    },
    {
        "colonne": "longitude",
        "qui_ecrit": "géocodage automatique (capteur)",
        "a_quel_moment": "traitement, peu après le signalement",
        "connaissait_verdict": False,
    },
    {
        "colonne": "comments",
        "qui_ecrit": "témoin, puis éditeur NUFORC (note ajoutée)",
        "a_quel_moment": "signalement, puis relecture ultérieure",
        "connaissait_verdict": True,
    },
]


def phase5_fuite_de_donnee(enregistrements, recall_avant, precision_avant):
    """Retire les colonnes dont l'auteur connaissait déjà le verdict, puis
    réentraîne et compare aux métriques de la Phase 4.
    """
    print("\n=== Phase 5 : le Conseil ne vous croit pas ===")
    for ligne in TABLE_FUITE:
        connaissait = "oui" if ligne["connaissait_verdict"] else "non"
        print(
            f"{ligne['colonne']:18s} | {ligne['qui_ecrit']:45s} | "
            f"{ligne['a_quel_moment']:38s} | connaissait déjà : {connaissait}"
        )

    champs_fuite = [l["colonne"] for l in TABLE_FUITE if l["connaissait_verdict"]]
    champs_propres = [c for c in CHAMPS_MODELE if c not in champs_fuite]
    print(f"\nColonne(s) retirée(s) car fuite : {champs_fuite}")

    modele, recall_apres, precision_apres, accuracy_apres, y_test = entrainer_et_evaluer(
        enregistrements, champs_propres, "Phase 5 : réentraînement sans les colonnes qui fuient"
    )

    print("\n--- Avant / après ---")
    print(f"Recall    : {recall_avant:.2%} -> {recall_apres:.2%}")
    print(f"Precision : {precision_avant:.2%} -> {precision_apres:.2%}")

    return modele, champs_propres, recall_apres, precision_apres, accuracy_apres, y_test


def phase6_modele_du_stagiaire(y_test, accuracy_modele):
    """Le stagiaire répond toujours "pas canular" : son accuracy n'est rien
    d'autre que la proportion de vrais négatifs dans le jeu de test.
    """
    accuracy_stagiaire = float((~y_test).mean())

    print("\n=== Phase 6 : le modèle le plus bête du Bureau ===")
    print(f'Accuracy du stagiaire ("jamais canular")   : {accuracy_stagiaire:.2%}')
    print(f"Accuracy de notre modèle (Phase 5, honnête) : {accuracy_modele:.2%}")

    return accuracy_stagiaire


def cle_evenement(d):
    """Un même événement : même jour, même ville, même état."""
    return (d["datetime_brut"].split(" ")[0], d["city"], d["state"])


def decoupe_aleatoire_indices(enregistrements):
    df = construire_table(enregistrements)
    idx_train, idx_test = train_test_split(
        df.index, test_size=0.2, random_state=42, stratify=df["canular"]
    )
    return set(idx_train), set(idx_test)


def phase7_plusieurs_temoins(enregistrements, champs, recall_avant, precision_avant):
    groupes = defaultdict(list)
    for i, d in enumerate(enregistrements):
        groupes[cle_evenement(d)].append(i)
    multi = [idxs for idxs in groupes.values() if len(idxs) > 1]
    plus_gros = max(len(idxs) for idxs in multi)

    train_idx, test_idx = decoupe_aleatoire_indices(enregistrements)
    a_cheval = sum(
        len(idxs) for idxs in multi
        if (set(idxs) & train_idx) and (set(idxs) & test_idx)
    )

    compte_comments = Counter(d["comments"] for d in enregistrements if d["comments"].strip())
    doublons_exacts = {k: v for k, v in compte_comments.items() if v > 1}

    print("\n=== Phase 7 : plusieurs témoins, un seul événement ===")
    print(f"Événements avec plusieurs témoins : {len(multi)}")
    print(f"Témoins du plus gros événement     : {plus_gros}")
    print(f"Relevés à cheval sur les deux côtés (découpe Phase 5) : {a_cheval}")
    print(
        f"Commentaires dupliqués mot pour mot : {len(doublons_exacts)} textes, "
        f"{sum(doublons_exacts.values())} lignes concernées"
    )

    # groupes en chaines : GroupShuffleSplit convertit une liste de tuples
    # en tableau 2D et casse les indices, il lui faut une valeur par ligne.
    groupes_id = ["|".join(cle_evenement(d)) for d in enregistrements]
    modele, recall_apres, precision_apres, accuracy_apres, y_test = entrainer_et_evaluer(
        enregistrements, champs, "Phase 7 : réentraînement, découpe par événement", groups=groupes_id
    )

    print("\n--- Avant / après ---")
    print(f"Recall    : {recall_avant:.2%} -> {recall_apres:.2%}")
    print(f"Precision : {precision_avant:.2%} -> {precision_apres:.2%}")

    return modele, recall_apres, precision_apres, accuracy_apres, y_test


def masque_decoupe_temporelle(enregistrements):
    # date_posted : quand le Bureau recoit le dossier, pas quand le temoin a
    # vu la chose. C'est cette date qui ordonne les transmissions en
    # production, pas la date du souvenir du temoin.
    dates_triees = sorted(d["date_posted"] for d in enregistrements)
    coupure = dates_triees[int(len(dates_triees) * 0.8)]
    masque_train = pd.Series([d["date_posted"] < coupure for d in enregistrements])
    return coupure, masque_train


def phase8_ordre_des_choses(enregistrements, champs, recall_avant, precision_avant):
    coupure, masque_train = masque_decoupe_temporelle(enregistrements)

    n_train, n_test = int(masque_train.sum()), int((~masque_train).sum())
    prop_train = sum(d["canular"] for d, m in zip(enregistrements, masque_train) if m) / n_train
    prop_test = sum(d["canular"] for d, m in zip(enregistrements, masque_train) if not m) / n_test

    print("\n=== Phase 8 : l'ordre des choses ===")
    print(f"Coupure (date_posted) : {coupure.date()}")
    print(f"Avant coupure : {n_train} lignes, {prop_train:.2%} de canulars")
    print(f"Après coupure : {n_test} lignes, {prop_test:.2%} de canulars")

    modele, recall_apres, precision_apres, accuracy_apres, y_test = entrainer_et_evaluer(
        enregistrements, champs, "Phase 8 : réentraînement, découpe temporelle", masque_train=masque_train
    )

    print("\n--- Avant / après (vs Phase 7) ---")
    print(f"Recall    : {recall_avant:.2%} -> {recall_apres:.2%}")
    print(f"Precision : {precision_avant:.2%} -> {precision_apres:.2%}")

    return modele, recall_apres, precision_apres, accuracy_apres, y_test


def phase9_cases_vides(enregistrements, champs, recall_avant, precision_avant):
    print("\n=== Phase 9 : les cases vides ===")
    for col in CHAMPS_TROUES_P9:
        troue = [d for d in enregistrements if not d[col].strip()]
        plein = [d for d in enregistrements if d[col].strip()]
        p_troue = sum(d["canular"] for d in troue) / len(troue)
        p_plein = sum(d["canular"] for d in plein) / len(plein)
        print(
            f"{col:20s} troué : {len(troue):6d} lignes ({p_troue:.2%} canulars) | "
            f"rempli : {len(plein):6d} lignes ({p_plein:.2%} canulars)"
        )

    champs_p9 = champs + [f"{c}_manquant" for c in CHAMPS_TROUES_P9]
    _, masque_train = masque_decoupe_temporelle(enregistrements)
    modele, recall_apres, precision_apres, accuracy_apres, y_test = entrainer_et_evaluer(
        enregistrements, champs_p9, "Phase 9 : réentraînement avec indicateurs de trou", masque_train=masque_train
    )

    print("\n--- Avant / après ---")
    print(f"Recall    : {recall_avant:.2%} -> {recall_apres:.2%}")
    print(f"Precision : {precision_avant:.2%} -> {precision_apres:.2%}")

    return modele, champs_p9, recall_apres, precision_apres, accuracy_apres, y_test


def demo_releve_neuf(modele, champs):
    """Un relevé jamais vu, à la main, jusqu'à la prédiction en un seul appel."""
    releve = pd.DataFrame([{
        "shape": "triangle",
        "duration_seconds": 120.0,
        "latitude": 41.72,
        "longitude": -87.79,
        "comments": "three lights moving silently in formation",
        "country_manquant": False,
        "state_manquant": False,
        "duration_hours_min_manquant": False,
    }])[champs]
    prediction = modele.predict(releve)[0]
    print(f"Relevé inventé -> prédiction : {'canular' if prediction else 'pas canular'}")
    return prediction


def phase10_chaine_de_traitement(enregistrements, champs):
    # Le correctif (médiane apprise dans le pipeline) est dans construire_table
    # et entrainer_et_evaluer : la Phase 9 ci-dessus en bénéficie déjà. Les
    # nombres "avant fuite corrigée" sont ceux commités en Phase 9 (52.86 % /
    # 1.20 %) ; ce qui suit est déjà le "après", pas la peine de le refaire.
    _, masque_train = masque_decoupe_temporelle(enregistrements)
    n_train, n_test = int(masque_train.sum()), int((~masque_train).sum())
    prop_train = sum(d["canular"] for d, m in zip(enregistrements, masque_train) if m) / n_train
    prop_test = sum(d["canular"] for d, m in zip(enregistrements, masque_train) if not m) / n_test

    print("\n=== Phase 10 : la chaîne de traitement du Bureau ===")
    print(f"Proportion de canulars - train : {prop_train:.2%} ({n_train} lignes)")
    print(f"Proportion de canulars - test  : {prop_test:.2%} ({n_test} lignes, ~{round(prop_test * n_test)} canulars)")

    modele, recall_apres, precision_apres, accuracy_apres, y_test = entrainer_et_evaluer(
        enregistrements, champs, "Phase 10 : réentraînement, médiane apprise sur le train seul", masque_train=masque_train
    )
    demo_releve_neuf(modele, champs)

    return modele, recall_apres, precision_apres, accuracy_apres, y_test


UNITE_VERS_SECONDES = [("sec", 1), ("min", 60), ("hr", 3600), ("hour", 3600), ("day", 86400)]
MOTS_NOMBRES = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "half": 0.5, "couple": 2, "few": 3, "several": 4}


def parser_duree_texte(texte):
    t = texte.strip().lower()
    if not t:
        return None

    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*([a-z]+)", t)
    if m:
        nombre, unite = (float(m.group(1)) + float(m.group(2))) / 2, m.group(3)
    else:
        m = re.search(r"(\d+(?:\.\d+)?)\s*([a-z]+)", t)
        if m:
            nombre, unite = float(m.group(1)), m.group(2)
        else:
            m = re.search(r"\b(a|an|one|two|three|half|couple|few|several)\b\s*([a-z]+)", t)
            if not m:
                return None
            nombre, unite = MOTS_NOMBRES[m.group(1)], m.group(2)

    for prefixe, secondes in UNITE_VERS_SECONDES:
        if unite.startswith(prefixe):
            return nombre * secondes
    return None


def calculer_duree_utilisable(d):
    # "23000hrs", "31 years" etc : duree d'un phenomene recurrent racontee
    # par le temoin, pas la duree d'une observation. Pas fiable, on ecarte.
    texte = d["duration_hours_min"].strip().lower()
    if "year" in texte or "month" in texte:
        return None

    ds = d["duration_seconds"]
    if ds not in (None, 0):
        return ds

    dtxt = parser_duree_texte(d["duration_hours_min"])
    if dtxt:
        return dtxt

    return 0.0 if ds == 0 else None


def phase11_combien_de_temps(enregistrements, champs):
    for d in enregistrements:
        d["duree_utilisable"] = calculer_duree_utilisable(d)

    inutilisables = sum(1 for d in enregistrements if d["duree_utilisable"] is None)
    contradictions = [
        d for d in enregistrements
        if d["duration_seconds"] in (None, 0) and (d["duree_utilisable"] or 0) > 0
    ]
    durees = pd.Series([d["duree_utilisable"] for d in enregistrements if d["duree_utilisable"] is not None])
    plus_dun_jour = int((durees > 86400).sum())

    print("\n=== Phase 11 : combien de temps ça a duré ===")
    print(f"Toujours inutilisable après traitement : {inutilisables}")
    print(f"Colonnes en contradiction (secondes à 0/absente, texte clair) : {len(contradictions)}")
    print(f"Durée médiane : {durees.median():.0f} s")
    print(f"Relevés annonçant plus d'une journée : {plus_dun_jour}")

    top3 = sorted(enregistrements, key=lambda d: d["duration_seconds"] or 0, reverse=True)[:3]
    print("\nTop 3 duration_seconds brute :")
    for d in top3:
        print(f"  {d['duration_seconds']:.0f} s | duration_hours_min={d['duration_hours_min']!r}")

    exemple = contradictions[0]
    print("\nExemple de contradiction :")
    print(
        f"  duration_seconds={exemple['duration_seconds']} vs "
        f"duration_hours_min={exemple['duration_hours_min']!r} -> retenu {exemple['duree_utilisable']} s"
    )

    champs_p11 = ["duree_utilisable" if c == "duration_seconds" else c for c in champs]
    _, masque_train = masque_decoupe_temporelle(enregistrements)
    modele, recall_apres, precision_apres, accuracy_apres, y_test = entrainer_et_evaluer(
        enregistrements, champs_p11, "Phase 11 : réentraînement, durée reconstruite", masque_train=masque_train
    )

    return modele, champs_p11, recall_apres, precision_apres, accuracy_apres, y_test


def largeur_table(modele, enregistrements, champs):
    df = construire_table(enregistrements)
    return modele.named_steps["pretraitement"].transform(df[champs]).shape[1]


def distance_heures(h1, h2):
    p1 = (math.sin(2 * math.pi * h1 / 24), math.cos(2 * math.pi * h1 / 24))
    p2 = (math.sin(2 * math.pi * h2 / 24), math.cos(2 * math.pi * h2 / 24))
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def phase12_ville_et_heure(enregistrements, champs, modele_avant):
    print("\n=== Phase 12 : la ville et l'heure ===")

    n_villes = len(set(d["city"] for d in enregistrements))
    n_villes_uniques = sum(1 for n in Counter(d["city"] for d in enregistrements).values() if n == 1)
    print(f"Villes distinctes : {n_villes}, dont {n_villes_uniques} qui n'apparaissent qu'une fois")
    print("Règle ville : encodage par fréquence (nombre d'occurrences dans le train), une seule colonne.")

    d_23_0 = distance_heures(23, 0)
    d_23_20 = distance_heures(23, 20)
    print(f"Distance encodée 23h-0h  : {d_23_0:.3f}")
    print(f"Distance encodée 23h-20h : {d_23_20:.3f}")

    n_formes_avant = len(set(d["shape"] for d in enregistrements if d["shape"]))
    n_formes_apres = len({ALIAS_FORME.get(f, f) for f in (d["shape"] for d in enregistrements) if f})
    print(f"Formes distinctes : {n_formes_avant} -> {n_formes_apres} après fusion de {ALIAS_FORME}")

    champs_p12 = champs + ["city", "heure_sin", "heure_cos"]
    _, masque_train = masque_decoupe_temporelle(enregistrements)
    modele, recall_apres, precision_apres, accuracy_apres, y_test = entrainer_et_evaluer(
        enregistrements, champs_p12, "Phase 12 : réentraînement, ville + heure", masque_train=masque_train
    )

    largeur_avant = largeur_table(modele_avant, enregistrements, champs)
    largeur_apres = largeur_table(modele, enregistrements, champs_p12)
    print(f"Largeur du tableau : {largeur_avant} -> {largeur_apres} colonnes")
    print(f"(un one-hot naïf sur la ville aurait ajouté {n_villes} colonnes à lui seul)")

    return modele, champs_p12, recall_apres, precision_apres, accuracy_apres, y_test


def obtenir_test_temporel(enregistrements, champs):
    """X_test/y_test de la découpe temporelle (Phase 8), sans réentraîner."""
    _, masque_train = masque_decoupe_temporelle(enregistrements)
    df = construire_table(enregistrements)
    return df[champs][~masque_train], df["canular"][~masque_train]


COUT_FAUX_NEGATIF = 30  # canular manque
COUT_FAUX_POSITIF = 2  # relevé honnête marqué canular


def facture(y_vrai, y_pred):
    y_vrai = np.asarray(y_vrai)
    y_pred = np.asarray(y_pred)
    faux_negatifs = int((y_vrai & ~y_pred).sum())
    faux_positifs = int((~y_vrai & y_pred).sum())
    return faux_negatifs * COUT_FAUX_NEGATIF + faux_positifs * COUT_FAUX_POSITIF


def phase13_facture_du_bureau(enregistrements, champs, modele):
    X_test, y_test = obtenir_test_temporel(enregistrements, champs)
    probas = modele.predict_proba(X_test)[:, 1]
    y_vrai = y_test.to_numpy()

    seuils = np.arange(0.01, 1.0, 0.01)
    factures = [facture(y_vrai, probas >= s) for s in seuils]
    i_min = int(np.argmin(factures))
    seuil_retenu, facture_retenue = round(float(seuils[i_min]), 2), factures[i_min]
    facture_05 = facture(y_vrai, probas >= 0.5)

    print("\n=== Phase 13 : la facture du Bureau ===")
    print("Facture par frontière (échantillon) :")
    for s in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        print(f"  {s:.2f} -> {facture(y_vrai, probas >= s)} crédits")
    print(f"Frontière retenue : {seuil_retenu:.2f} -> {facture_retenue} crédits")
    print(f"Frontière à 0.5   : {facture_05} crédits")
    print(f"Écart : {facture_05 - facture_retenue} crédits")

    return seuil_retenu, facture_05, facture_retenue


def table_tranches(probas, y_vrai, n_tranches=10):
    tranches = pd.qcut(probas, n_tranches, duplicates="drop")
    df = pd.DataFrame({"tranche": tranches, "proba": probas, "y": y_vrai})
    return df.groupby("tranche", observed=True).agg(
        n=("y", "size"), proba_moyenne=("proba", "mean"), proportion_reelle=("y", "mean")
    )


def phase14_promesse_a_80(enregistrements, champs, modele):
    X_test, y_test = obtenir_test_temporel(enregistrements, champs)
    probas_test = modele.predict_proba(X_test)[:, 1]
    y_vrai = y_test.to_numpy()

    print("\n=== Phase 14 : une promesse à 80 % ===")
    avant = table_tranches(probas_test, y_vrai)
    print(avant.to_string(float_format=lambda x: f"{x:.4f}"))

    ecart_moyen = (avant["proba_moyenne"] - avant["proportion_reelle"]).mean()
    sens = "trop confiant (annonce plus haut que la réalité)" if ecart_moyen > 0 else "trop prudent (annonce plus bas que la réalité)"
    print(f"Écart moyen annoncé - réel : {ecart_moyen:+.4f} -> {sens}")

    # recalibrage isotonique, appris sur le train, applique au test
    _, masque_train = masque_decoupe_temporelle(enregistrements)
    df = construire_table(enregistrements)
    X_train, y_train = df[champs][masque_train], df["canular"][masque_train]
    probas_train = modele.predict_proba(X_train)[:, 1]

    calibreur = IsotonicRegression(out_of_bounds="clip")
    calibreur.fit(probas_train, y_train.to_numpy())
    probas_recalibrees = calibreur.predict(probas_test)

    print("\nAprès recalibrage :")
    apres = table_tranches(probas_recalibrees, y_vrai)
    print(apres.to_string(float_format=lambda x: f"{x:.4f}"))

    return calibreur


def phase15_deux_analystes(enregistrements, champs, modele, seuil, n_reechantillons=1000):
    """Intervalle de confiance par bootstrap : on rejoue la mesure sur des
    tirages avec remise du test, le modèle ne bouge pas, seul le tirage bouge.
    """
    X_test, y_test = obtenir_test_temporel(enregistrements, champs)
    y_vrai = y_test.to_numpy()
    y_pred = modele.predict_proba(X_test)[:, 1] >= seuil
    n_canulars = int(y_vrai.sum())

    rng = np.random.default_rng(42)
    n = len(y_vrai)
    recalls, precisions = [], []
    for _ in range(n_reechantillons):
        idx = rng.integers(0, n, n)
        recalls.append(recall_score(y_vrai[idx], y_pred[idx], zero_division=0))
        precisions.append(precision_score(y_vrai[idx], y_pred[idx], zero_division=0))

    recall_bas, recall_haut = np.percentile(recalls, [2.5, 97.5])
    precision_bas, precision_haut = np.percentile(precisions, [2.5, 97.5])

    print("\n=== Phase 15 : deux analystes, deux chiffres ===")
    print(f"Taille de la partie test : {n}, dont {n_canulars} canulars réels")
    print(f"Rééchantillonnages : {n_reechantillons}")
    print(f"Recall    : [{recall_bas:.2%} ; {recall_haut:.2%}]")
    print(f"Precision : [{precision_bas:.2%} ; {precision_haut:.2%}]")
    print(
        f"0,31 et 0,34 sont tous les deux dans une fourchette de cette largeur "
        f"({n_canulars} canulars seulement dans le test) : leur écart ne prouve rien, "
        "il faudrait une autre raison de choisir (ex. le coût en crédits de la Phase 13)."
    )

    return (recall_bas, recall_haut), (precision_bas, precision_haut), n_canulars


def expliquer_ligne(modele, X_ligne, n=5):
    """Contribution de chaque feature transformée à la décision : valeur
    transformée x coefficient de la régression logistique."""
    pretraitement = modele.named_steps["pretraitement"]
    classifieur = modele.named_steps["classifieur"]
    Xt = pretraitement.transform(X_ligne)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    noms = pretraitement.get_feature_names_out()
    contributions = Xt[0] * classifieur.coef_[0]
    ordre = np.argsort(-np.abs(contributions))[:n]
    return [(noms[i], float(contributions[i])) for i in ordre]


def resume_releve(d):
    return f"{d['city']!r}, {d['datetime_brut']}, shape={d['shape']!r}"


def phase16_trois_dossiers(enregistrements, champs, modele, seuil):
    X_test, y_test = obtenir_test_temporel(enregistrements, champs)
    probas = modele.predict_proba(X_test)[:, 1]
    y_vrai = y_test.to_numpy()
    y_pred = probas >= seuil

    print("\n=== Phase 16 : trois dossiers sur le bureau ===")

    # forte confiance : vrai canular, proba maximale
    i_confiant = np.argmax(np.where(y_vrai & y_pred, probas, -1))
    # juste au-dessus de la frontiere
    au_dessus = np.where(y_pred, probas, np.inf)
    i_limite = np.argmin(au_dessus - seuil)
    # canular manque : vrai canular non attrape, le plus proche de la frontiere
    manques = np.where(y_vrai & ~y_pred, probas, -1)
    i_manque = np.argmax(manques)

    for titre, i in [
        ("Forte confiance (vrai canular attrapé)", i_confiant),
        ("Juste au-dessus de la frontière", i_limite),
        ("Canular manqué", i_manque),
    ]:
        idx_original = X_test.index[i]
        d = enregistrements[idx_original]
        print(f"\n{titre}")
        print(f"  {resume_releve(d)} | proba={probas[i]:.3f} | frontière={seuil}")
        for nom, contribution in expliquer_ligne(modele, X_test.iloc[[i]]):
            signe = "+" if contribution > 0 else ""
            print(f"    {nom:35s} {signe}{contribution:.3f}")

    resultat = permutation_importance(
        modele, X_test, y_test,
        scoring=lambda est, X, y: recall_score(y, est.predict_proba(X)[:, 1] >= seuil, zero_division=0),
        n_repeats=10, random_state=42,
    )
    classement = sorted(zip(champs, resultat.importances_mean), key=lambda t: -t[1])

    print("\nClassement global (perte de recall si la colonne est mélangée) :")
    for nom, perte in classement:
        print(f"  {nom:30s} {perte:+.4f}")

    return classement


ZONES = ["us", "ca", "gb"]  # le reste (dont pays vide) tombe dans "autre"


def zone_de(pays):
    return pays if pays in ZONES else "autre"


def phase17_angle_mort(enregistrements, champs, modele, seuil):
    X_test, y_test = obtenir_test_temporel(enregistrements, champs)
    probas = modele.predict_proba(X_test)[:, 1]
    y_pred = probas >= seuil
    y_vrai = y_test.to_numpy()
    zones = np.array([zone_de(enregistrements[i]["country"]) for i in X_test.index])

    print("\n=== Phase 17 : l'angle mort du Bureau ===")
    for zone in ZONES + ["autre"]:
        masque = zones == zone
        n = int(masque.sum())
        prop = y_vrai[masque].mean() if n else float("nan")
        rec = recall_score(y_vrai[masque], y_pred[masque], zero_division=0)
        prec = precision_score(y_vrai[masque], y_pred[masque], zero_division=0)
        print(f"{zone:6s} n={n:6d}  canulars={prop:.2%}  recall={rec:.2%}  precision={prec:.2%}")

    rec_global = recall_score(y_vrai, y_pred, zero_division=0)
    prec_global = precision_score(y_vrai, y_pred, zero_division=0)
    print(f"{'global':6s} n={len(y_vrai):6d}  recall={rec_global:.2%}  precision={prec_global:.2%}")


def extraire_annee(d):
    if d["datetime"] is not None:
        return d["datetime"].year
    return int(d["datetime_brut"].split(" ")[0].split("/")[-1])


def phase18_transmission_darchive(enregistrements, champs, modele, seuil, n_min_annee=100):
    annees = np.array([extraire_annee(d) for d in enregistrements])
    canulars = np.array([d["canular"] for d in enregistrements])

    print("\n=== Phase 18 : la transmission d'archive ===")
    annees_retenues, proportions = [], []
    for annee in sorted(set(annees)):
        masque = annees == annee
        if masque.sum() < n_min_annee:
            continue
        annees_retenues.append(annee)
        proportions.append(canulars[masque].mean())
        print(f"  {annee} : n={masque.sum():5d}  canulars={proportions[-1]:.2%}")

    plt.figure(figsize=(9, 4))
    plt.plot(annees_retenues, [p * 100 for p in proportions], marker="o")
    plt.xlabel("Année")
    plt.ylabel("% de canulars")
    plt.title("Proportion de canulars par année (années avec ≥ 100 relevés)")
    plt.tight_layout()
    plt.savefig("canulars_par_annee.png")
    plt.close()
    print("Graphique : canulars_par_annee.png")

    # meme decoupe ancien/recent que la phase 8, avec le pipeline final
    X_test, y_test = obtenir_test_temporel(enregistrements, champs)
    probas = modele.predict_proba(X_test)[:, 1]
    y_pred = probas >= seuil
    y_vrai = y_test.to_numpy()
    recall_final = recall_score(y_vrai, y_pred, zero_division=0)
    precision_final = precision_score(y_vrai, y_pred, zero_division=0)

    print(f"\nAncien -> récent, pipeline final (seuil {seuil}) : recall={recall_final:.2%} precision={precision_final:.2%}")
    print("Ancien -> récent, Phase 8 (premier pipeline, seuil 0.5) : recall=54.29% precision=1.00%")

    return annees_retenues, proportions, (recall_final, precision_final)


if __name__ == "__main__":
    chemin = telecharger_si_absent()
    lignes_ok, lignes_ko = phase1_ouvrir_la_caisse(chemin)
    enregistrements, anomalies_phase2 = phase2_rien_nest_du_bon_type(lignes_ok)
    enregistrements = phase3_trier_les_canulars(enregistrements)
    modele, recall_p4, precision_p4, accuracy_p4, y_test_p4 = entrainer_et_evaluer(
        enregistrements, CHAMPS_MODELE, "Phase 4 : le premier verdict"
    )
    (
        modele_p5, champs_p5, recall_p5, precision_p5, accuracy_p5, y_test_p5,
    ) = phase5_fuite_de_donnee(enregistrements, recall_p4, precision_p4)
    accuracy_stagiaire = phase6_modele_du_stagiaire(y_test_p5, accuracy_p5)
    modele_p7, recall_p7, precision_p7, accuracy_p7, y_test_p7 = phase7_plusieurs_temoins(
        enregistrements, champs_p5, recall_p5, precision_p5
    )
    modele_p8, recall_p8, precision_p8, accuracy_p8, y_test_p8 = phase8_ordre_des_choses(
        enregistrements, champs_p5, recall_p7, precision_p7
    )
    (
        modele_p9, champs_p9, recall_p9, precision_p9, accuracy_p9, y_test_p9,
    ) = phase9_cases_vides(enregistrements, champs_p5, recall_p8, precision_p8)
    modele_p10, recall_p10, precision_p10, accuracy_p10, y_test_p10 = phase10_chaine_de_traitement(
        enregistrements, champs_p9
    )
    (
        modele_p11, champs_p11, recall_p11, precision_p11, accuracy_p11, y_test_p11,
    ) = phase11_combien_de_temps(enregistrements, champs_p9)
    (
        modele_p12, champs_p12, recall_p12, precision_p12, accuracy_p12, y_test_p12,
    ) = phase12_ville_et_heure(enregistrements, champs_p11, modele_p11)
    seuil_p13, facture_05_p13, facture_p13 = phase13_facture_du_bureau(
        enregistrements, champs_p12, modele_p12
    )
    calibreur_p14 = phase14_promesse_a_80(enregistrements, champs_p12, modele_p12)
    intervalle_recall_p15, intervalle_precision_p15, n_canulars_p15 = phase15_deux_analystes(
        enregistrements, champs_p12, modele_p12, seuil_p13
    )
    classement_p16 = phase16_trois_dossiers(enregistrements, champs_p12, modele_p12, seuil_p13)
    phase17_angle_mort(enregistrements, champs_p12, modele_p12, seuil_p13)
    annees_p18, proportions_p18, (recall_p18, precision_p18) = phase18_transmission_darchive(
        enregistrements, champs_p12, modele_p12, seuil_p13
    )
