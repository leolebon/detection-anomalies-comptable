# Journal Entry Anomaly Detection

[![tests](https://github.com/leolebon/detection-anomalies-comptable/actions/workflows/tests.yml/badge.svg)](https://github.com/leolebon/detection-anomalies-comptable/actions/workflows/tests.yml)

**Ranking the journal entries an auditor should review first, in a French general ledger (FEC), with a plain-language reason for every alert.**

Auditors cannot review tens of thousands of ledger lines by hand. This tool reads a general ledger in the French *Fichier des Écritures Comptables* (FEC) format, combines classic audit tests with an unsupervised machine learning model, and ranks every entry by risk. The auditor stays in charge: the tool prioritises and explains, it does not decide.

## Results

On one synthetic year of activity (42,467 entries, 210 hidden anomalies of 6 types, i.e. 0.5%):

| Detector | Precision@50 | Recall@500 | Average precision |
| --- | --- | --- | --- |
| Audit rules alone | 0.44 | 1.00 | 0.50 |
| Isolation Forest alone | 0.56 | 0.34 | 0.18 |
| Local Outlier Factor alone | 0.36 | 0.17 | 0.05 |
| Autoencoder alone | 0.02 | 0.37 | 0.05 |
| **Combined risk score** | **0.98** | **1.00** | **0.75** |

*Precision@50: share of real anomalies among the 50 entries an auditor would review first. Recall@500: share of all anomalies found in the top 500. A random detector would score about 0.005 in average precision.*

**What this shows:**
- **Rules and models cover each other's weaknesses.** The rules catch every known fraud pattern but return a score from 0 to 6, so hundreds of entries tie and their order is arbitrary. The model ranks entries by how unusual they are and acts as a tie-breaker. Combined, 49 of the top 50 entries are real anomalies.
- **Unsupervised models only see what the features show.** They find year-end revenue entries and round amounts, but miss duplicate invoices, amounts split below the approval threshold and self-approval: nothing in an entry *on its own* reveals them.
- **Benford's law is a screening tool, not a detector.** The ledger is in close conformity (MAD = 0.0020) even though the chi-square test rejects it (p = 0.00008): with 42,000 entries, the chi-square test flags negligible deviations, which is why auditors rely on the MAD.
- **Segregation of duties.** 35 entries were entered and approved by the same accountant, and 35 were entered by the two managers, each approving the other's: a textbook *management override of controls* pattern (ISA 240).

## How it works

```
FEC file
  └─> one row per journal entry
        ├─> 6 audit rules ─────────────────────┐
        └─> 13 features ─> Isolation Forest ───┴─> combined risk score ─> ranked list + reasons (SHAP)
                                                                           └─> Streamlit app, Excel export
```

1. **Audit rules** (`anomalies/rules.py`): weekend postings, round amounts, amounts just below the approval threshold, duplicate invoices, self-approval, year-end revenue posted as manual entries.
2. **Benford's law** (`anomalies/benford.py`): first-digit test with chi-square and mean absolute deviation (Nigrini thresholds).
3. **Features** (`anomalies/features.py`): amount (log scale), cents, day of week and year, approval delay, journal, revenue account, deviation from the counterparty's usual amounts, user posting frequency.
4. **Unsupervised models** (`notebooks/03_models.ipynb`): Isolation Forest, Local Outlier Factor and an autoencoder, never trained on the answer key.
5. **Combined score and explanations** (`anomalies/pipeline.py`, `anomalies/explications.py`): 90% rules, 10% model rank; SHAP values turn each alert into a sentence such as *"amount just below the approval threshold; entered and approved by the same person"*.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate           # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m anomalies.generate     # creates data/fec.csv and data/verite_terrain.csv
pytest                           # runs the test suite
streamlit run app.py             # opens the app in your browser
```

Requires Python 3.10 to 3.12.

## Project structure

```
app.py                       Streamlit app
anomalies/
  generate.py                synthetic FEC generator with hidden anomalies
  ecritures.py               loads the FEC and aggregates lines into entries
  benford.py                 Benford's law test
  rules.py                   audit rules
  features.py                feature engineering
  evaluation.py              precision@k, recall@k
  explications.py            plain-language reasons (rules + SHAP)
  pipeline.py                end-to-end pipeline: FEC to ranked list
notebooks/
  01_exploration.ipynb       exploratory analysis of the ledger
  02_tests_audit.ipynb       evaluation of the audit rules and Benford's law
  03_models.ipynb            unsupervised models and combined score
tests/                       automated tests (pytest, run on every push)
```

## Data

All data is **synthetic**: no real company data is used. The generator injects known anomalies and keeps a separate answer key (`verite_terrain.csv`), used only to *evaluate* the detectors, never to train them. The `Utilisateur` (entered by) and `Validateur` (approved by) columns are not part of the FEC standard; they mimic the audit trail of accounting software.

The `data/` folder contains ready-to-use ledgers to try the app (upload any `fec_*.csv` file), each with its answer key (`*_corrected.csv`):

| File | Entries | Hidden anomalies |
| --- | --- | --- |
| `fec.csv` | 42,467 | 210 (demo ledger) |
| `fec_casual.csv` | 25,600 | 126 |
| `fec_lot_of_frauds.csv` | 17,135 | 336 |
| `fec_without_frauds.csv` | 13,593 | 0 (every alert is a false positive) |

## Limitations

- The anomalies are known in advance and follow clear patterns; real fraud is rarer, more varied and deliberately hidden.
- Five of the six rules reach 100% precision because normal synthetic entries never break them; on a real ledger they would raise more false alerts.
- Before use on a client ledger: features comparing entries with each other (to catch duplicates and splitting), validation on real data, and auditor feedback on false alerts to tune the weights.

## Tech stack

Python, pandas, NumPy, SciPy, scikit-learn, SHAP, Streamlit, pytest, GitHub Actions.

## Acknowledgements

The synthetic data generator and test scaffolding were set up with the help of an AI assistant. The exploration, the application, the audit tests and their analysis are my own work.

---

### En français

Outil de détection d'écritures comptables suspectes dans un FEC : règles d'audit (loi de Benford, séparation des tâches, doublons…) combinées à un modèle de machine learning non supervisé, avec une explication en clair pour chaque alerte et une application Streamlit. Données entièrement synthétiques. Le code est commenté en français.
