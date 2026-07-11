"""PrixImmoTN — prédiction des prix immobiliers (Streamlit + scikit-learn)."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from data_generator import GOVERNORATES, PROPERTY_TYPES
from model import predict_price, price_band, train_model

st.set_page_config(
    page_title="PrixImmoTN",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; max-width: 1180px; }
      h1 { font-family: Georgia, "Times New Roman", serif !important; letter-spacing: -0.02em; }
      .metric-card {
        background: linear-gradient(145deg, #0f766e 0%, #115e59 55%, #134e4a 100%);
        color: #ecfdf5; border-radius: 16px; padding: 1.25rem 1.4rem;
        box-shadow: 0 12px 30px rgba(15, 118, 110, 0.25);
      }
      .metric-card .label { opacity: 0.85; font-size: 0.9rem; }
      .metric-card .value { font-size: 2rem; font-weight: 700; margin-top: 0.25rem; }
      .subtle { color: #64748b; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Entraînement du modèle…")
def load_model():
    return train_model()


result = load_model()

st.title("PrixImmoTN")
st.markdown(
    '<p class="subtle">Estimation ML des prix immobiliers en Tunisie (TND) — Random Forest sur données synthétiques réalistes.</p>',
    unsafe_allow_html=True,
)

m1, m2, m3 = st.columns(3)
m1.metric("MAE (test)", f"{result.mae:,.0f} TND")
m2.metric("R² (test)", f"{result.r2:.3f}")
m3.metric("Échantillons", f"{len(result.df):,}")

tab_pred, tab_data, tab_model = st.tabs(["Estimation", "Marché", "Modèle"])

with tab_pred:
    left, right = st.columns([1.05, 1])
    with left:
        st.subheader("Caractéristiques du bien")
        gouvernorat = st.selectbox("Gouvernorat", list(GOVERNORATES.keys()), index=0)
        ptype = st.selectbox("Type", list(PROPERTY_TYPES.keys()), index=0)
        surface = st.slider("Surface (m²)", 35, 320, 95)
        chambres = st.slider("Chambres", 1, 8, 3)
        sdb = st.slider("Salles de bain", 1, 4, 1)
        age = st.slider("Âge du bien (ans)", 0, 45, 8)
        etage = st.slider("Étage", 0, 10, 2 if ptype in ("Appartement", "Studio") else 0)
        c1, c2 = st.columns(2)
        parking = int(c1.checkbox("Parking", value=True))
        ascenseur = int(c2.checkbox("Ascenseur", value=ptype in ("Appartement", "Studio")))
        c3, c4 = st.columns(2)
        vue_mer = int(c3.checkbox("Vue mer", value=False))
        renove = int(c4.checkbox("Rénové", value=False))

        payload = {
            "gouvernorat": gouvernorat,
            "type": ptype,
            "surface_m2": float(surface),
            "chambres": int(chambres),
            "salles_de_bain": int(sdb),
            "age_ans": int(age),
            "etage": int(etage),
            "parking": parking,
            "ascenseur": ascenseur,
            "vue_mer": vue_mer,
            "renove": renove,
        }

    with right:
        price = predict_price(result.pipeline, payload)
        low, high = price_band(price)
        st.markdown(
            f"""
            <div class="metric-card">
              <div class="label">Prix estimé</div>
              <div class="value">{price:,.0f} TND</div>
              <div class="label" style="margin-top:0.6rem">Fourchette ±8% : {low:,.0f} — {high:,.0f} TND</div>
              <div class="label">Soit environ {price / max(surface, 1):,.0f} TND / m²</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "Estimation indicative à but pédagogique — ne remplace pas une expertise immobilière."
        )

with tab_data:
    df = result.df
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(
            df,
            x="gouvernorat",
            y="prix_tnd",
            color="gouvernorat",
            title="Prix par gouvernorat",
        )
        fig.update_layout(showlegend=False, yaxis_title="Prix (TND)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig2 = px.scatter(
            df.sample(min(400, len(df)), random_state=1),
            x="surface_m2",
            y="prix_tnd",
            color="type",
            title="Surface vs prix",
            opacity=0.75,
        )
        fig2.update_layout(xaxis_title="Surface (m²)", yaxis_title="Prix (TND)")
        st.plotly_chart(fig2, use_container_width=True)
    st.dataframe(df.head(40), use_container_width=True)

with tab_model:
    st.subheader("Importance des variables")
    top = result.importances.head(12)
    fig3 = px.bar(
        top.sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        title="Top features (Random Forest)",
    )
    st.plotly_chart(fig3, use_container_width=True)
    st.markdown(
        """
        **Pipeline**
        - One-hot encoding des variables catégorielles
        - `RandomForestRegressor` (220 arbres)
        - Split train/test 80/20
        """
    )
