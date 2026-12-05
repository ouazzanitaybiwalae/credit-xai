"""Chargement du German Credit Dataset (OpenML 'credit-g') et encodage."""
import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder

CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "credit-g.csv")


def load_data():
    """Retourne X (variables) et y (1 = défaut, 0 = bon payeur).

    Le fichier est téléchargé une seule fois depuis OpenML puis mis en cache
    dans data/credit-g.csv (utile hors-ligne et pour la CI).
    """
    if os.path.exists(CACHE):
        df = pd.read_csv(CACHE)
    else:
        from sklearn.datasets import fetch_openml
        df = fetch_openml("credit-g", version=1, as_frame=True).frame
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        df.to_csv(CACHE, index=False)
    y = (df["class"] == "bad").astype(int)
    X = df.drop(columns="class")
    return X, y


def build_encoder(X):
    """Encodage ordinal : 1 colonne par variable d'origine -> SHAP lisibles."""
    cat = X.select_dtypes(include=["category", "object"]).columns.tolist()
    enc = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                unknown_value=-1), cat)],
        remainder="passthrough", verbose_feature_names_out=False)
    enc.set_output(transform="pandas")
    return enc
