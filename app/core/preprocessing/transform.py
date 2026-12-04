#       !! apres la séparation !!      #
#Valeurs manquantes
#outliers 
#Encodage
#normalisation
"""Transformations apprises sur le train et réutilisées sur le test et à la prédiction."""
import math

import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from app.core.split import split_data


def _choice(params, key, default, allowed):
    value = params.get(key, default)
    if value not in allowed:
        raise ValueError(f"Valeur incorrecte pour {key} : {value}.")
    return value


def _missing(train, params):
    numeric = train.select_dtypes(include="number").columns
    num_rule = _choice(params, "numeric_strategy", "median", ("median", "mean", "drop"))
    cat_rule = _choice(params, "categorical_strategy", "mode", ("mode", "drop"))
    drop_columns = []
    replacements = {}
    for col in train:
        rule = num_rule if col in numeric else cat_rule
        if rule == "drop":
            drop_columns.append(col)
            continue
        observed = train[col].dropna()
        if observed.empty:
            raise ValueError(f"« {col} » est vide dans le train. Retirez cet attribut.")
        if rule == "mode":
            replacements[col] = observed.value_counts().idxmax()
        else:
            replacements[col] = observed.mean() if rule == "mean" else observed.median()

    def apply(frame):
        result = frame.dropna(subset=drop_columns).copy() if drop_columns else frame.copy()
        for col, value in replacements.items():
            if result[col].isna().any():
                if col in numeric:
                    result[col] = result[col].astype(float)
                result[col] = result[col].fillna(value)
        return result

    return apply


def _outliers(train, params):
    method = _choice(params, "method", "clip", ("clip", "drop", "none"))
    if method == "none":
        return lambda frame: frame.copy()
    try:
        factor = float(params.get("factor", 1.5))
    except (TypeError, ValueError):
        raise ValueError("Le coefficient IQR doit être un nombre.") from None
    if not math.isfinite(factor) or factor < 0.5:
        raise ValueError("Le coefficient IQR doit être supérieur ou égal à 0,5.")
    numeric = train.select_dtypes(include="number").columns
    columns = params.get("columns", [])
    if not isinstance(columns, list) or any(c not in numeric for c in columns):
        raise ValueError("Sélectionnez des attributs numériques pour les outliers.")
    bounds = {}
    for col in columns or list(numeric):
        q1, q3 = train[col].dropna().quantile([0.25, 0.75])
        if pd.isna(q1) or pd.isna(q3):
            raise ValueError(f"Impossible de calculer les quartiles de « {col} » sur le train.")
        margin = (q3 - q1) * factor
        bounds[col] = (q1 - margin, q3 + margin)

    def apply(frame):
        result = frame.copy()
        keep = pd.Series(True, index=frame.index)
        for col, (low, high) in bounds.items():
            if method == "clip":
                result[col] = frame[col].astype(float).clip(low, high)
            else:
                keep &= frame[col].isna() | frame[col].between(low, high)
        return result.loc[keep]

    return apply


def _encoding(train, params):
    rules = params.get("encodings", {})
    if not isinstance(rules, dict):
        raise ValueError("Les encodages doivent être associés à des colonnes.")
    encoders = {}
    output_names = set(train.columns) - set(rules)
    for col, method in rules.items():
        if col not in train or col in train.select_dtypes(include="number").columns:
            raise ValueError(f"« {col} » doit être un attribut catégoriel.")
        if method not in ("label", "onehot"):
            raise ValueError(f"Encodage inconnu pour « {col} ».")
        series = train[col]
        levels = sorted(series.dropna().astype(str).unique())
        if isinstance(series.dtype, pd.CategoricalDtype) and series.dtype.ordered:
            observed = set(levels)
            levels = [str(v) for v in series.cat.categories if str(v) in observed]
        if not levels:
            raise ValueError(f"Aucune catégorie observée dans « {col} » sur le train.")
        names = [col] if method == "label" else [f"{col}_{level}" for level in levels]
        if output_names.intersection(names):
            raise ValueError(f"L'encodage de « {col} » crée un nom de colonne déjà utilisé.")
        output_names.update(names)
        encoders[col] = (method, levels, names)

    def apply(frame):
        result = frame.drop(columns=list(encoders)).copy()
        for col, (method, levels, names) in encoders.items():
            if frame[col].isna().any():
                raise ValueError(f"Complétez les valeurs manquantes de « {col} » avant l'encodage.")
            values = frame[col].astype(str)
            if method == "label":
                # Le code 0 est réservé aux catégories absentes du train.
                codes = {level: i for i, level in enumerate(levels, start=1)}
                result[col] = values.map(codes).fillna(0).astype(int)
            else:
                indicators = {name: (values == level).astype(int)
                              for name, level in zip(names, levels)}
                result = pd.concat([result, pd.DataFrame(indicators, index=frame.index)], axis=1)
        return result

    return apply


def _normalization(train, params):
    method = _choice(params, "method", "zscore", ("zscore", "minmax"))
    columns = train.select_dtypes(include="number").columns
    if columns.empty:
        raise ValueError("Aucun attribut numérique à normaliser.")
    if train[columns].isna().all().any():
        raise ValueError("Retirez ou complétez les attributs entièrement vides dans le train.")
    scaler = StandardScaler() if method == "zscore" else MinMaxScaler()
    scaler.fit(train[columns])

    def apply(frame):
        result = frame.copy()
        result[columns] = scaler.transform(frame[columns])
        return result

    return apply


TRANSFORMS = {
    "missing": _missing,
    "outliers": _outliers,
    "encoding": _encoding,
    "normalization": _normalization,
}


def for_prediction(name, apply):
    def transform_row(frame):
        result = apply(frame)
        if len(result) != len(frame):
            raise ValueError(f"Cette saisie est exclue par la règle de suppression « {name} ». "
                             "Vérifiez les valeurs du formulaire.")
        return result

    return transform_row


def original_split(state):
    if state["X_train"] is None:
        raise ValueError("Séparez d'abord les données en train et test.")
    settings = next(entry["params"] for entry in state["history"] if entry["step"] == "split")
    return split_data(state["df"], state["target"],
                      train_ratio=float(settings.get("train_ratio", 0.8)),
                      random_state=int(settings.get("random_state", 42)),
                      stratify=bool(settings.get("stratify", True)))


def recipe(state):
    return {entry["step"]: entry["params"] for entry in state["history"]
            if entry["step"] in TRANSFORMS}


def prepare(split, steps):
    train, test, y_train, y_test = split
    fitted = {}
    # Les indicatrices One-Hot et les codes Label gardent leur valeur.
    numeric_inputs = list(train.select_dtypes(include="number").columns)
    for name, fit in TRANSFORMS.items():
        if name not in steps:
            continue
        params = steps[name]
        if name == "normalization":
            apply = fit(train[numeric_inputs], params)
        else:
            apply = fit(train, params)
        train, test = apply(train), apply(test)
        if train.empty or test.empty:
            raise ValueError(f"L'étape « {name} » rend le train ou le test vide.")
        fitted[name] = apply
    labels_train = y_train.loc[train.index]
    if steps and labels_train.nunique() < y_train.nunique():
        raise ValueError("La suppression des lignes élimine une classe entière du train.")
    return (train, test, labels_train, y_test.loc[test.index]), fitted
