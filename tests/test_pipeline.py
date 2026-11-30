"""Test de bout en bout du pipeline (étape 5). Lance-le avec :  pytest tests/test_pipeline.py -v

Il ne passe que si TOUTES les étapes précédentes sont faites (règles, variables, évaluation).
"""

import pandas as pd

from anomalies.generate import generer
from anomalies.pipeline import analyser_fec


def test_pipeline_de_bout_en_bout():
    fec, verite = generer(n_factures=6_000, seed=123)
    for col in ["EcritureDate", "PieceDate", "ValidDate"]:
        fec[col] = pd.to_datetime(fec[col], format="%Y%m%d")

    resultat = analyser_fec(fec, n_explications=30)

    # une ligne par écriture, triée par score décroissant
    assert len(resultat) == fec["EcritureNum"].nunique()
    assert resultat["score"].is_monotonic_decreasing
    assert resultat["score"].between(0, 1).all()

    # chaque écriture expliquée a une raison en clair
    assert (resultat["raisons"].head(30) != "").all()

    # les 20 premières écritures sont presque toutes de vraies anomalies
    precision_top20 = resultat["EcritureNum"].head(20).isin(verite["EcritureNum"]).mean()
    assert precision_top20 >= 0.9, f"Seulement {precision_top20:.0%} de vraies anomalies dans le top 20"
