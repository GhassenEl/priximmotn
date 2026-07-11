"""Modèle Random Forest — prédiction prix immobilier (TND)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data_generator import generate_dataset

FEATURE_COLS = [
    "gouvernorat",
    "type",
    "surface_m2",
    "chambres",
    "salles_de_bain",
    "age_ans",
    "etage",
    "parking",
    "ascenseur",
    "vue_mer",
    "renove",
]
CAT_COLS = ["gouvernorat", "type"]
NUM_COLS = [c for c in FEATURE_COLS if c not in CAT_COLS]


@dataclass
class TrainResult:
    pipeline: Pipeline
    mae: float
    r2: float
    df: pd.DataFrame
    importances: pd.DataFrame


def train_model(n_samples: int = 1200, seed: int = 42) -> TrainResult:
    df = generate_dataset(n_samples, seed)
    x = df[FEATURE_COLS]
    y = df["prix_tnd"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=seed
    )

    pre = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CAT_COLS,
            ),
            ("num", "passthrough", NUM_COLS),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=220,
        max_depth=14,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
    )
    pipe = Pipeline([("pre", pre), ("rf", model)])
    pipe.fit(x_train, y_train)

    pred = pipe.predict(x_test)
    mae = float(mean_absolute_error(y_test, pred))
    r2 = float(r2_score(y_test, pred))

    ohe = pipe.named_steps["pre"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(CAT_COLS))
    feature_names = cat_names + NUM_COLS
    importances = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": pipe.named_steps["rf"].feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return TrainResult(pipeline=pipe, mae=mae, r2=r2, df=df, importances=importances)


def predict_price(pipeline: Pipeline, payload: dict) -> float:
    row = pd.DataFrame([{k: payload[k] for k in FEATURE_COLS}])
    return float(pipeline.predict(row)[0])


def price_band(price: float, relative: float = 0.08) -> tuple[float, float]:
    return price * (1 - relative), price * (1 + relative)
