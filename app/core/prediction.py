import pandas as pd

from app.core.preprocessing.history import replay


def feature_columns(state):
    return [c for c in state["df"].columns if c != state["target"]]


def schema(state):
    if not state["target"]:
        raise ValueError("Définissez d'abord la colonne cible, à l'étape Importer.")
    df = state["df"]
    features = []
    for c in feature_columns(state):
        s = df[c].dropna()
        if pd.api.types.is_numeric_dtype(df[c]):
            features.append({"name": c, "type": "numeric",
                             "min": s.min() if len(s) else None,
                             "max": s.max() if len(s) else None,
                             "mean": round(float(s.mean()), 3) if len(s) else None})
        else:
            features.append({"name": c, "type": "categorical",
                             "options": [str(v) for v in s.value_counts().index]})
    return {"target": state["target"], "features": features}


def _input_row(state, values):
    df = state["df"]
    row = {}
    for c in feature_columns(state):
        v = values.get(c)
        if v is None or v == "":
            raise ValueError(f"Remplissez aussi : {c}.")
        if pd.api.types.is_numeric_dtype(df[c]):
            try:
                row[c] = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"« {c} » doit être un nombre.")
        else:
            row[c] = str(v)
    X = pd.DataFrame([row])
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            X[c] = X[c].astype(df[c].dtype)
    return X


def _align(X, model, raw_columns):
    expected = list(getattr(model, "feature_names_in_", X.columns))
    missing = [c for c in expected if c not in X.columns]
    not_dummies = [c for c in missing if not any(c.startswith(f"{r}_") for r in raw_columns)]
    if not_dummies:
        raise ValueError(f"Après le prétraitement, il manque : {', '.join(not_dummies)}. "
                         "Une étape n'enregistre pas sa fonction apply dans l'historique.")
    return X.reindex(columns=expected, fill_value=0)


def predict_one(state, model_name, values):
    model = state["models"].get(model_name)
    if model is None:
        raise ValueError("Ce modèle n'est pas entraîné sur le serveur : entraînez-le à l'étape 4.")

    X = replay(state["history"], _input_row(state, values))
    X = _align(X, model, feature_columns(state))

    text_cols = X.select_dtypes(exclude=["number", "bool"]).columns.tolist()
    if text_cols:
        raise ValueError(f"Attributs encore en texte après le prétraitement : {', '.join(text_cols)}.")
    X = X.astype(float)
    if X.isna().any().any():
        raise ValueError("La saisie contient encore des valeurs manquantes après le prétraitement.")

    prediction = model.predict(X)[0]
    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = {str(c): float(p) for c, p in zip(model.classes_, model.predict_proba(X)[0])}
    return {"prediction": str(prediction), "probabilities": probabilities}
