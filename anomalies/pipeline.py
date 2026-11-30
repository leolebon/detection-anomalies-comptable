"""
Étape 5 — Le pipeline complet, du FEC à la liste priorisée (FOURNI).

Il enchaîne tout ce que tu as construit :
    FEC -> écritures -> règles + variables -> Isolation Forest
        -> score combiné (étape 4d) -> explications des premières alertes

C'est ce que l'app Streamlit appelle quand on charge un fichier.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from anomalies.ecritures import resumer_ecritures
from anomalies.evaluation import rang_normalise
from anomalies.explications import contributions_shap, expliquer
from anomalies.features import construire_features
from anomalies.rules import REGLES, appliquer_regles

POIDS_REGLES = 0.9  # le meilleur poids trouvé dans le carnet 03 (section 7)


def analyser_fec(fec: pd.DataFrame, n_explications: int = 200, seed: int = 0) -> pd.DataFrame:
    """Analyse un FEC et renvoie une ligne par écriture, triée du plus au moins suspect.

    Colonnes ajoutées à celles de resumer_ecritures :
        score        : score de risque combiné, entre 0 et 1
        score_modele : rang de l'écriture selon l'Isolation Forest (entre 0 et 1)
        nb_alertes   : nombre de règles déclenchées
        une colonne booléenne par règle (weekend, montant_rond, ...)
        raisons      : l'explication en clair (seulement pour les n_explications
                       premières écritures, car SHAP est coûteux ; vide ailleurs)
    """
    ecritures = resumer_ecritures(fec)
    alertes = appliquer_regles(ecritures)

    X = construire_features(ecritures)
    Xs = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns, index=X.index)
    modele = IsolationForest(n_estimators=300, random_state=seed).fit(Xs)
    score_modele = rang_normalise(pd.Series(-modele.score_samples(Xs), index=ecritures.index))

    resultat = ecritures.copy()
    resultat["score"] = POIDS_REGLES * alertes["nb_alertes"] / len(REGLES) + (1 - POIDS_REGLES) * score_modele
    resultat["score_modele"] = score_modele
    resultat["nb_alertes"] = alertes["nb_alertes"]
    for regle in REGLES:
        resultat[regle] = alertes[regle]

    resultat = resultat.sort_values("score", ascending=False)
    premieres = resultat.index[:n_explications]
    contributions = contributions_shap(modele, Xs.loc[premieres])
    resultat["raisons"] = expliquer(alertes.loc[premieres], contributions).reindex(resultat.index).fillna("")
    return resultat.reset_index(drop=True)
