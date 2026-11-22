"""
EXERCICE — Étape 4a : fabriquer les variables (feature engineering).

Un modèle de machine learning ne comprend que des nombres. Ce module
transforme le tableau `ecritures` (une ligne par écriture) en une matrice
de variables numériques : une ligne par écriture, une colonne par variable.

Chaque fonction prend `ecritures` et renvoie une Series numérique de même
index (sauf `journaux`, qui renvoie plusieurs colonnes).

Ta mission : remplacer chaque `raise NotImplementedError` par ton code.
Vérifie ton travail avec :   pytest tests/test_features.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def log_montant(ecritures: pd.DataFrame) -> pd.Series:
    """Le log10 du montant (voir la question 6 du carnet 01 : les montants
    s'étalent sur plusieurs ordres de grandeur, le log les rend comparables).

    Indice : np.log10(...)
    """
    return np.log10(ecritures["montant"])


def centimes_nuls(ecritures: pd.DataFrame) -> pd.Series:
    """1 si le montant n'a pas de centimes (1 200,00), 0 sinon (1 200,50).

    Indices :
      - convertis d'abord en centimes entiers pour éviter les erreurs d'arrondi :
        (ecritures["montant"] * 100).round().astype("int64")
      - puis l'opérateur % et .astype(int) pour passer de True/False à 1/0.
    """
    cents = (ecritures["montant"] * 100).round().astype("int64")
    return (cents % 100 == 0).astype("int64")


def jour_semaine(ecritures: pd.DataFrame) -> pd.Series:
    """Le jour de la semaine de l'écriture (lundi = 0, dimanche = 6)."""
    return ecritures["EcritureDate"].dt.day_of_week


def jour_annee(ecritures: pd.DataFrame) -> pd.Series:
    """Le numéro du jour dans l'année (1er janvier = 1, 31 décembre = 365)."""
    return ecritures["EcritureDate"].dt.day_of_year


def delai_validation(ecritures: pd.DataFrame) -> pd.Series:
    """Le nombre de jours entre la date de l'écriture et sa date de validation.

    Indice : soustraire deux colonnes de dates donne des durées ;
    .dt.days les convertit en nombre de jours.
    """
    return ecritures["ValidDate"].dt.day_of_year - ecritures["EcritureDate"].dt.day_of_year


def compte_produit(ecritures: pd.DataFrame) -> pd.Series:
    """1 si l'écriture mouvemente un compte de produit (classe 7), 0 sinon.

    Indice : tu as déjà écrit presque la même chose dans regle_fin_exercice.
    """
    return ecritures["comptes"].str.contains(r"\b7").astype("int64")


def ecart_tiers(ecritures: pd.DataFrame) -> pd.Series:
    """L'écart entre le log10 du montant et le log10 du montant MÉDIAN
    des écritures du même tiers. 0 pour les écritures sans tiers.

    Exemple : un fournisseur facture d'habitude autour de 1 000 € (log10 = 3) ;
    une facture de 10 000 € (log10 = 4) a un écart de +1, soit 10 fois plus
    que d'habitude.

    Indices :
      - groupby("tiers")[...].transform("median") renvoie, pour CHAQUE ligne,
        la médiane de son groupe (contrairement à .median() qui renvoie une
        ligne par groupe) ;
      - .where(condition, 0.0) remplace par 0 là où la condition est fausse.
    """
    median = ecritures.groupby("tiers")["montant"].transform("median")
    return (log_montant(ecritures)-np.log10(median))


def frequence_utilisateur(ecritures: pd.DataFrame) -> pd.Series:
    """La part des écritures saisies par l'utilisateur de cette écriture.

    Exemple : si amartin a saisi 20 % des écritures, toutes ses écritures
    valent 0.20. Une personne qui saisit rarement aura une valeur proche de 0.

    Indices : value_counts(normalize=True), puis .map(...) pour reporter
    la valeur de chaque utilisateur sur ses écritures.
    """
    frequences = ecritures["Utilisateur"].value_counts(normalize=True)
    return ecritures["Utilisateur"].map(frequences)


def journaux(ecritures: pd.DataFrame) -> pd.DataFrame:
    """Une colonne 0/1 par journal : journal_AC, journal_BQ, journal_OD, journal_VE.

    On ne peut pas donner "AC" ou "BQ" à un modèle : il faut des nombres.
    C'est le « one-hot encoding ».

    Indice : pd.get_dummies(..., prefix="journal").astype(int)
    """
    return pd.get_dummies(ecritures["JournalCode"], prefix="journal").astype(int)

# ---------------------------------------------------------------------------
# FOURNI : assemble toutes les variables (rien à coder ici)
# ---------------------------------------------------------------------------

def construire_features(ecritures: pd.DataFrame) -> pd.DataFrame:
    """La matrice complète : une ligne par écriture, une colonne par variable."""
    variables = pd.DataFrame({
        "log_montant": log_montant(ecritures),
        "centimes_nuls": centimes_nuls(ecritures),
        "jour_semaine": jour_semaine(ecritures),
        "jour_annee": jour_annee(ecritures),
        "delai_validation": delai_validation(ecritures),
        "compte_produit": compte_produit(ecritures),
        "ecart_tiers": ecart_tiers(ecritures),
        "frequence_utilisateur": frequence_utilisateur(ecritures),
        "nb_lignes": ecritures["nb_lignes"],
    })
    return pd.concat([variables, journaux(ecritures)], axis=1)
