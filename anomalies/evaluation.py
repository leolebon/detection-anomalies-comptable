"""
EXERCICE — Étape 4c : évaluer un détecteur comme un auditeur.

Un modèle de détection donne un SCORE à chaque écriture : plus il est
élevé, plus l'écriture est suspecte. L'auditeur trie par score et examine
les premières. Les bonnes questions sont donc :

  - précision@k : parmi les k écritures les plus suspectes, quelle part
                  sont de vraies anomalies ?
  - rappel@k    : quelle part de TOUTES les anomalies se trouve dans
                  les k premières ?

Ta mission : remplacer chaque `raise NotImplementedError` par ton code.
Vérifie ton travail avec :   pytest tests/test_evaluation.py -v
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import average_precision_score


def precision_at_k(scores: pd.Series, labels: pd.Series, k: int) -> float:
    """Part de vraies anomalies parmi les k écritures au score le plus élevé.

    scores : un score par écriture (plus haut = plus suspect)
    labels : 1 si l'écriture est une vraie anomalie, 0 sinon (même index)"""
    one = scores.nlargest(k).index
    return labels.loc[one].mean()


def recall_at_k(scores: pd.Series, labels: pd.Series, k: int) -> float:
    """Part de TOUTES les vraies anomalies qui se trouvent dans les k premières."""
    return precision_at_k(scores, labels, k)*k/labels.sum()


# ---------------------------------------------------------------------------
# FOURNI (rien à coder ici)
# ---------------------------------------------------------------------------

def evaluer(scores: pd.Series, labels: pd.Series) -> dict:
    """Les trois mesures de l'étape 4 pour un détecteur.

    average_precision : résume toute la courbe précision-rappel en un nombre
    entre 0 et 1. Un détecteur au hasard obtient la part d'anomalies (≈ 0.005).
    """
    return {
        "precision@50": precision_at_k(scores, labels, 50),
        "recall@500": recall_at_k(scores, labels, 500),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def rang_normalise(scores: pd.Series) -> pd.Series:
    """Transforme des scores quelconques en rangs entre 0 et 1
    (1 = le plus suspect). Utile pour combiner des scores d'échelles
    différentes (étape 4d)."""
    return scores.rank(pct=True)
