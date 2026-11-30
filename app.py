# App Streamlit : classe les écritures d'un FEC par niveau de risque
# Lancement : streamlit run app.py

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from anomalies.ecritures import charger_fec
from anomalies.explications import PHRASES_REGLES
from anomalies.generate import generer
from anomalies.pipeline import analyser_fec

st.set_page_config(page_title="Journal Entry Anomaly Detection", layout="wide")
st.title("Journal Entry Anomaly Detection")
st.write("Upload a FEC file to see which entries should be reviewed first.")


@st.cache_data
def analyser(contenu):
    fec = charger_fec(io.BytesIO(contenu))
    return fec, analyser_fec(fec)


@st.cache_data
def fec_demo():
    # en ligne il n'y a pas de dossier data/, donc on génère le FEC de démo
    if Path("data/fec.csv").exists():
        return Path("data/fec.csv").read_bytes()
    fec, _ = generer()
    return fec.to_csv(index=False).encode()


fichier = st.file_uploader("FEC file (CSV)", type="csv")
if fichier:
    contenu = fichier.getvalue()
else:
    st.info("No file uploaded, using the demo ledger (synthetic data).")
    contenu = fec_demo()

with st.spinner("Analysing..."):
    fec, resultat = analyser(contenu)

# filtres
st.sidebar.header("Filters")
n = st.sidebar.slider("Number of entries", 10, 200, 50, step=10)
journaux = st.sidebar.multiselect("Journal", sorted(resultat["JournalCode"].unique()))
users = st.sidebar.multiselect("Entered by", sorted(resultat["Utilisateur"].unique()))
regles = st.sidebar.multiselect("Alert type", list(PHRASES_REGLES))

df = resultat
if journaux:
    df = df[df["JournalCode"].isin(journaux)]
if users:
    df = df[df["Utilisateur"].isin(users)]
if regles:
    df = df[df[regles].any(axis=1)]
top = df.head(n)

col1, col2, col3 = st.columns(3)
col1.metric("Entries", len(resultat))
col2.metric("Rule alerts", int((resultat["nb_alertes"] > 0).sum()))
col3.metric("Shown", len(top))

# liste des écritures à revoir
cols = ["EcritureNum", "EcritureDate", "JournalCode", "montant", "tiers",
        "Utilisateur", "Validateur", "score", "raisons"]
st.subheader("Entries to review")
st.dataframe(
    top[cols],
    hide_index=True,
    width="stretch",
    column_config={
        "EcritureDate": st.column_config.DateColumn("Date", format="DD/MM/YYYY"),
        "montant": st.column_config.NumberColumn("Amount", format="%.2f €"),
        "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=1),
        "raisons": st.column_config.TextColumn("Reasons", width="large"),
    },
)

# export excel
buffer = io.BytesIO()
top[cols].to_excel(buffer, index=False)
st.download_button("Export to Excel", buffer.getvalue(), file_name="ecritures_a_revoir.xlsx")

# détail d'une écriture
st.subheader("Entry details")
if len(top) == 0:
    st.write("No entry with these filters.")
else:
    num = st.selectbox("Entry", top["EcritureNum"])
    raisons = top.loc[top["EcritureNum"] == num, "raisons"].iloc[0]
    st.write("**Reasons:**", raisons if raisons else "-")
    lignes = fec[fec["EcritureNum"] == num]
    st.dataframe(lignes[["CompteNum", "CompteLib", "CompAuxNum", "PieceRef", "EcritureLib", "Debit", "Credit"]],
                 hide_index=True, width="stretch")