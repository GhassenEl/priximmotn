"""Jeu de données synthétique — marché immobilier tunisien (TND)."""

from __future__ import annotations

import numpy as np
import pandas as pd

GOVERNORATES = {
    "Tunis": 1.45,
    "Ariana": 1.35,
    "Ben Arous": 1.20,
    "La Manouba": 1.05,
    "Nabeul": 1.15,
    "Sousse": 1.25,
    "Monastir": 1.10,
    "Sfax": 1.00,
    "Gabès": 0.85,
    "Bizerte": 0.95,
}

PROPERTY_TYPES = {
    "Appartement": 1.0,
    "Maison": 1.18,
    "Villa": 1.55,
    "Studio": 0.82,
}


def generate_dataset(n: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    govs = list(GOVERNORATES.keys())
    types = list(PROPERTY_TYPES.keys())

    rows = []
    for _ in range(n):
        gov = rng.choice(govs)
        ptype = rng.choice(types, p=[0.45, 0.25, 0.15, 0.15])
        surface = float(rng.integers(35, 320))
        rooms = int(max(1, round(surface / 38 + rng.normal(0, 0.6))))
        rooms = min(rooms, 8)
        bathrooms = int(max(1, min(4, rooms // 2 + rng.integers(0, 2))))
        age = int(rng.integers(0, 45))
        floor = int(rng.integers(0, 10)) if ptype in ("Appartement", "Studio") else 0
        parking = int(rng.random() > 0.45)
        elevator = int(ptype in ("Appartement", "Studio") and (floor >= 3 or rng.random() > 0.5))
        sea_view = int(gov in ("Tunis", "Nabeul", "Sousse", "Monastir", "Bizerte") and rng.random() > 0.72)
        renovated = int(age > 15 and rng.random() > 0.55)

        base_m2 = 2200 * GOVERNORATES[gov] * PROPERTY_TYPES[ptype]
        price = (
            base_m2 * surface
            * (1 + 0.04 * rooms)
            * (1 + 0.03 * bathrooms)
            * (1 - 0.006 * age)
            * (1 + 0.06 * parking)
            * (1 + 0.04 * elevator)
            * (1 + 0.12 * sea_view)
            * (1 + 0.08 * renovated)
            * (1 + rng.normal(0, 0.08))
        )
        price = max(45_000, price)

        rows.append(
            {
                "gouvernorat": gov,
                "type": ptype,
                "surface_m2": round(surface, 1),
                "chambres": rooms,
                "salles_de_bain": bathrooms,
                "age_ans": age,
                "etage": floor,
                "parking": parking,
                "ascenseur": elevator,
                "vue_mer": sea_view,
                "renove": renovated,
                "prix_tnd": round(float(price), 0),
            }
        )

    return pd.DataFrame(rows)
