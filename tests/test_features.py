"""Tests des variables de l'étape 4a. Lance-les avec :  pytest tests/test_features.py -v"""

import pandas as pd
import pytest

from anomalies.features import (
    centimes_nuls,
    compte_produit,
    construire_features,
    delai_validation,
    ecart_tiers,
    frequence_utilisateur,
    jour_annee,
    jour_semaine,
    journaux,
    log_montant,
)


@pytest.fixture
def ecritures():
    """Cinq écritures fabriquées à la main."""
    return pd.DataFrame({
        "EcritureNum": ["AC1", "AC2", "AC3", "BQ1", "OD1"],
        "JournalCode": ["AC", "AC", "AC", "BQ", "OD"],
        "EcritureDate": pd.to_datetime(["2025-01-01", "2025-03-15", "2025-03-20", "2025-03-16", "2025-12-31"]),
        "ValidDate": pd.to_datetime(["2025-01-03", "2025-03-15", "2025-03-27", "2025-03-17", "2025-12-31"]),
        "Utilisateur": ["amartin", "amartin", "amartin", "bdurand", "fsimon"],
        "montant": [100.0, 1_000.0, 10_000.0, 1_234.56, 45_000.50],
        "tiers": ["F001", "F001", "F001", "F002", ""],
        "comptes": ["401000 445660 607000", "401000 445660 607000", "401000 445660 622600",
                    "401000 512000", "411000 445710 706000"],
        "nb_lignes": [3, 3, 3, 2, 3],
    })


def test_log_montant(ecritures):
    assert log_montant(ecritures).tolist() == pytest.approx([2.0, 3.0, 4.0, 3.0915, 4.6532], abs=1e-4)


def test_centimes_nuls(ecritures):
    assert centimes_nuls(ecritures).tolist() == [1, 1, 1, 0, 0]


def test_jour_semaine(ecritures):
    # mercredi, samedi, jeudi, dimanche, mercredi
    assert jour_semaine(ecritures).tolist() == [2, 5, 3, 6, 2]


def test_jour_annee(ecritures):
    assert jour_annee(ecritures).tolist() == [1, 74, 79, 75, 365]


def test_delai_validation(ecritures):
    assert delai_validation(ecritures).tolist() == [2, 0, 7, 1, 0]


def test_compte_produit(ecritures):
    assert compte_produit(ecritures).tolist() == [0, 0, 0, 0, 1]


def test_ecart_tiers(ecritures):
    # F001 : médiane des log10 = 3 -> écarts -1, 0, +1 ; F002 seul -> 0 ; sans tiers -> 0
    assert ecart_tiers(ecritures).tolist() == pytest.approx([-1.0, 0.0, 1.0, 0.0, 0.0])


def test_frequence_utilisateur(ecritures):
    assert frequence_utilisateur(ecritures).tolist() == pytest.approx([0.6, 0.6, 0.6, 0.2, 0.2])


def test_journaux(ecritures):
    j = journaux(ecritures)
    assert list(j.columns) == ["journal_AC", "journal_BQ", "journal_OD"]
    assert j["journal_AC"].tolist() == [1, 1, 1, 0, 0]
    assert j.sum(axis=1).eq(1).all(), "Chaque écriture appartient à un seul journal"


def test_construire_features_que_des_nombres(ecritures):
    X = construire_features(ecritures)
    assert len(X) == len(ecritures)
    assert all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes), "Un modèle n'accepte que des nombres"
    assert not X.isna().any().any(), "Aucune valeur manquante autorisée"
