# PrixImmoTN

Prédiction des **prix immobiliers** en Tunisie (TND) avec **Python**, **scikit-learn** et **Streamlit**.

## Lancer

```bash
cd priximmotn
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
streamlit run app.py
```

Ouvre ensuite http://localhost:8501

## Fonctionnalités

- Estimation interactive (gouvernorat, type, surface, chambres…)
- Fourchette de prix ±8 %
- Visualisations marché (boxplots, scatter)
- Importance des variables du Random Forest

## Stack

Python · pandas · scikit-learn · Streamlit · Plotly

## Licence

MIT
