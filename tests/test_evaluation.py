"""Tests des mesures de l'étape 4c. Lance-les avec :  pytest tests/test_evaluation.py -v"""

import pandas as pd
import pytest

from anomalies.evaluation import evaluer, precision_at_k, recall_at_k


@pytest.fixture
def exemple():
    scores = pd.Series([0.9, 0.1, 0.8, 0.3, 0.7, 0.2])
    labels = pd.Series([1, 0, 0, 1, 1, 0])
    return scores, labels


def test_precision_at_k(exemple):
    scores, labels = exemple
    # ordre des scores : 0.9 (1), 0.8 (0), 0.7 (1), 0.3 (1), 0.2 (0), 0.1 (0)
    assert precision_at_k(scores, labels, 1) == pytest.approx(1.0)
    assert precision_at_k(scores, labels, 2) == pytest.approx(0.5)
    assert precision_at_k(scores, labels, 4) == pytest.approx(0.75)


def test_recall_at_k(exemple):
    scores, labels = exemple
    assert recall_at_k(scores, labels, 1) == pytest.approx(1 / 3)
    assert recall_at_k(scores, labels, 3) == pytest.approx(2 / 3)
    assert recall_at_k(scores, labels, 6) == pytest.approx(1.0)


def test_fonctionne_avec_un_index_quelconque():
    # l'index ne commence pas à 0 et n'est pas trié
    scores = pd.Series([0.2, 0.9, 0.5], index=[10, 3, 7])
    labels = pd.Series([0, 1, 0], index=[10, 3, 7])
    assert precision_at_k(scores, labels, 1) == pytest.approx(1.0)
    assert recall_at_k(scores, labels, 1) == pytest.approx(1.0)


def test_evaluer_detecteur_parfait():
    labels = pd.Series([0] * 900 + [1] * 100)
    scores = labels.astype(float)  # le score est la réponse : détecteur parfait
    res = evaluer(scores, labels)
    assert res["precision@50"] == pytest.approx(1.0)
    assert res["recall@500"] == pytest.approx(1.0)
    assert res["average_precision"] == pytest.approx(1.0)
