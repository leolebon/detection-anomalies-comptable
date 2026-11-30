"""
Étape 5a — Expliquer chaque alerte en langage clair.

Un auditeur ne peut rien faire d'un score de 0,87 : il lui faut une raison
qu'il peut vérifier et écrire dans son dossier. Ce module produit, pour
chaque écriture suspecte, une phrase comme :

    "posted on a weekend; amount far from this counterparty's usual amounts"

Deux sources de raisons :
  1. les règles d'audit déclenchées (étape 3) : la raison est directe ;
  2. le modèle (Isolation Forest) : SHAP mesure, pour une écriture donnée,
     combien chaque variable l'a poussée vers « suspecte ». On garde les
     variables qui ont le plus poussé."""

from __future__ import annotations

import pandas as pd
import shap

# Une phrase par règle d'audit (les noms sont ceux de anomalies/rules.py)
PHRASES_REGLES = {
    "weekend": "posted on a weekend",
    "montant_rond": "perfectly round amount",
    "sous_seuil": "amount just below the approval threshold",
    "doublon": "possible duplicate of an earlier invoice",
    "auto_validation": "entered and approved by the same person",
    "fin_exercice": "revenue posted as a manual entry at year end",
}

# Une phrase par variable du modèle (les noms sont ceux de anomalies/features.py)
PHRASES_VARIABLES = {
    "log_montant": "unusual amount",
    "centimes_nuls": "amount with no cents",
    "jour_semaine": "unusual day of the week",
    "jour_annee": "unusual time of year",
    "delai_validation": "unusual delay before approval",
    "compte_produit": "posts to a revenue account",
    "ecart_tiers": "amount far from this counterparty's usual amounts",
    "frequence_utilisateur": "entered by someone who rarely posts entries",
    "nb_lignes": "unusual number of lines",
    "journal_AC": "unusual for the purchases journal",
    "journal_BQ": "unusual for the bank journal",
    "journal_OD": "manual entry (miscellaneous journal)",
    "journal_VE": "unusual for the sales journal",
}


# Variables du modèle qui répètent ce que dit déjà une règle : inutile de les citer deux fois
REDONDANCES = {
    "weekend": ["jour_semaine"],
    "montant_rond": ["centimes_nuls"],
    "fin_exercice": ["compte_produit", "journal_OD", "jour_annee"],
}


def contributions_shap(modele, Xs: pd.DataFrame) -> pd.DataFrame:
    """Valeurs SHAP de chaque variable pour chaque écriture de Xs.

    Pour un Isolation Forest, une valeur NÉGATIVE pousse l'écriture vers
    « anomalie », une valeur positive vers « normale ».
    """
    explainer = shap.TreeExplainer(modele)
    valeurs = explainer.shap_values(Xs)
    return pd.DataFrame(valeurs, columns=Xs.columns, index=Xs.index)


def raisons_modele(contributions: pd.Series, n: int = 2, seuil: float = -0.1) -> list[str]:
    """Les n variables qui ont le plus poussé UNE écriture vers « anomalie »
    (valeurs SHAP les plus négatives, sous le seuil), traduites en phrases."""
    plus_fortes = contributions[contributions < seuil].sort_values().head(n)
    return [PHRASES_VARIABLES.get(nom, nom) for nom in plus_fortes.index]


def expliquer(alertes: pd.DataFrame, contributions: pd.DataFrame, n: int = 2) -> pd.Series:
    """Une phrase d'explication par écriture.

    alertes       : une colonne booléenne par règle (sortie de appliquer_regles), même index
    contributions : valeurs SHAP (sortie de contributions_shap), même index
    """
    phrases = {}
    for idx in contributions.index:
        declenchees = [r for r in PHRASES_REGLES if alertes.at[idx, r]]
        deja_dit = [v for r in declenchees for v in REDONDANCES.get(r, [])]
        regles = [PHRASES_REGLES[r] for r in declenchees]
        modele = raisons_modele(contributions.loc[idx].drop(deja_dit), n)
        phrases[idx] = "; ".join(regles + modele) or "unusual combination of characteristics"
    return pd.Series(phrases)
