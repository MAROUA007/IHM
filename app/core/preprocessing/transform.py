"""Transformations APRÈS la séparation train / test.

RÈGLE : tout ce qui s'apprend (médiane, moyenne, mode, bornes IQR, catégories,
moyenne / écart-type, min / max) est calculé sur le TRAIN seulement, puis
appliqué au train ET au test. Le test ne perd jamais de ligne : l'évaluation
porte toujours sur le même jeu.

Logique pure : aucun import Flask.

Architecture « recette » :
  - `state["history"]` ne contient que des paramètres JSON (pas d'objets) ;
  - `prepare(split, steps)` repart du split d'origine et applique toujours les
    étapes dans le même ordre : valeurs manquantes -> outliers -> encodage
    -> normalisation ;
  - chaque étape apprend sur le train et renvoie `apply(frame, drop=False)` :
      * `drop=True` (train uniquement) autorise la suppression de lignes ;
      * par défaut, `apply` ne retire JAMAIS de ligne : c'est ce qu'utilise le
        test et la page Prédiction.

Étapes et paramètres (clé de `steps` -> params) :
  "missing"       {"numeric_strategy": "median"|"mean"|"drop",
                   "categorical_strategy": "mode"|"drop"}
  "outliers"      {"method": "clip"|"drop"|"none", "factor": 1.5,
                   "columns": [...], "max_drop_percent": 5.0}
  "encoding"      {"encodings": {"colonne": "onehot"|"label"}}
  "normalization" {"method": "zscore"|"minmax"}
"""
import math

import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from app.core.split import split_data

DEFAULT_IQR_FACTOR = 1.5
DEFAULT_MAX_DROP_PERCENT = 5.0
MAX_OUTLIER_EXAMPLES = 8


def numeric_features(X):
    """Attributs numériques (hors booléens)."""
    return [c for c in X.columns
            if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]


def categorical_features(X):
    """Attributs non numériques (hors booléens)."""
    return [c for c in X.columns
            if not pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]


def iqr_bounds(s, factor=DEFAULT_IQR_FACTOR):
    """Quartiles et bornes de la règle des boxplots (Q1 - k*IQR, Q3 + k*IQR).

    Utilisé par la page Explorer (boxplots) et par le traitement des outliers.
    Retourne None si la série est vide.
    """
    s = pd.Series(s).dropna()
    if s.empty:
        return None
    q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
    iqr = q3 - q1
    return {"q1": q1, "q3": q3, "iqr": iqr,
            "low": q1 - factor * iqr, "high": q3 + factor * iqr}


def _choice(params, key, default, allowed):
    value = params.get(key, default)
    if value not in allowed:
        raise ValueError(f"Valeur incorrecte pour {key} : {value}.")
    return value


# ---------------------------------------------------------------------------
# Valeurs manquantes
# ---------------------------------------------------------------------------
def _missing(train, params):
    """Médiane / moyenne / mode appris sur le train.

    "drop" supprime les lignes incomplètes du TRAIN seulement. Le test et les
    saisies de prédiction sont complétés avec la médiane / le mode du train.
    """
    numeric = train.select_dtypes(include="number").columns
    num_rule = _choice(params, "numeric_strategy", "median", ("median", "mean", "drop"))
    cat_rule = _choice(params, "categorical_strategy", "mode", ("mode", "drop"))
    drop_columns = []
    replacements = {}
    for col in train:
        rule = num_rule if col in numeric else cat_rule
        observed = train[col].dropna()
        if observed.empty:
            raise ValueError(f"« {col} » est vide dans le train. Retirez cet attribut.")
        if rule == "drop":
            drop_columns.append(col)
        # Valeur apprise sur le train, utilisée pour le test même en mode "drop".
        if col in numeric:
            replacements[col] = observed.mean() if rule == "mean" else observed.median()
        else:
            replacements[col] = observed.value_counts().idxmax()

    def apply(frame, drop=False):
        result = frame.copy()
        if drop and drop_columns:
            result = result.dropna(subset=drop_columns)
        for col, value in replacements.items():
            if result[col].isna().any():
                if col in numeric:
                    result[col] = result[col].astype(float)
                elif isinstance(result[col].dtype, pd.CategoricalDtype) \
                        and value not in result[col].cat.categories:
                    result[col] = result[col].cat.add_categories([value])
                result[col] = result[col].fillna(value)
        return result

    return apply


# ---------------------------------------------------------------------------
# Outliers (règle des boxplots : Q1 - k*IQR, Q3 + k*IQR)
# ---------------------------------------------------------------------------
def _parse_factor(value):
    try:
        factor = float(value)
    except (TypeError, ValueError):
        raise ValueError("Le coefficient IQR doit être un nombre.") from None
    if not math.isfinite(factor) or factor < 0.5:
        raise ValueError("Le coefficient IQR doit être supérieur ou égal à 0,5.")
    return factor


def _bounds(train, columns, factor):
    """Bornes apprises sur le train : ({colonne: (bas, haut)}, colonnes ignorées).

    Une colonne dont l'IQR est nul (binaire 0/1, quasi constante) est ignorée :
    ses bornes seraient dégénérées et écraseraient la variable.
    """
    bounds, ignored = {}, []
    for col in columns:
        observed = train[col].dropna()
        if observed.empty:
            raise ValueError(f"Impossible de calculer les quartiles de « {col} » sur le train.")
        q1, q3 = observed.quantile([0.25, 0.75])
        iqr = float(q3 - q1)
        if iqr == 0:
            ignored.append(col)
            continue
        bounds[col] = (float(q1) - factor * iqr, float(q3) + factor * iqr)
    return bounds, ignored


def _outside(frame, bounds):
    """Masque des lignes ayant au moins une valeur hors bornes (NaN ignoré)."""
    mask = pd.Series(False, index=frame.index)
    for col, (low, high) in bounds.items():
        mask |= (frame[col] < low) | (frame[col] > high)
    return mask


def detect_outliers(X_train, X_test=None, columns=None, factor=DEFAULT_IQR_FACTOR):
    """Aperçu sans modification : ce que verrait le boxplot de chaque attribut.

    Bornes apprises sur le train, nombre de valeurs hors bornes dans le train
    et le test, quelques exemples. Résultat prêt pour `jsonify`.
    """
    factor = _parse_factor(factor)
    numeric = list(X_train.select_dtypes(include="number").columns)
    columns = list(columns) if columns else numeric
    if any(c not in numeric for c in columns):
        raise ValueError("Sélectionnez des attributs numériques pour les outliers.")
    bounds, ignored = _bounds(X_train, columns, factor)
    n = len(X_train)
    rows = []
    for col, (low, high) in bounds.items():
        out = X_train.loc[(X_train[col] < low) | (X_train[col] > high), col].sort_values()
        half = MAX_OUTLIER_EXAMPLES // 2
        examples = out.tolist() if len(out) <= MAX_OUTLIER_EXAMPLES \
            else out.head(half).tolist() + out.tail(half).tolist()
        n_test = None
        if X_test is not None and col in X_test:
            n_test = int(((X_test[col] < low) | (X_test[col] > high)).sum())
        q1, q3 = X_train[col].dropna().quantile([0.25, 0.75])
        rows.append({"column": col, "q1": round(float(q1), 4), "q3": round(float(q3), 4),
                     "iqr": round(float(q3 - q1), 4),
                     "low": round(low, 4), "high": round(high, 4),
                     "n_train": int(len(out)),
                     "percent_train": round(len(out) / n * 100, 1) if n else 0.0,
                     "n_test": n_test,
                     "examples": [round(float(v), 4) for v in examples]})
    n_rows = int(_outside(X_train, bounds).sum())
    return {"factor": factor, "columns": rows, "ignored": ignored,
            "rows_with_outliers": n_rows,
            "percent_rows": round(n_rows / n * 100, 1) if n else 0.0}


def _outliers(train, params):
    """clip : ramène aux bornes (train et test).

    drop : supprime les lignes du TRAIN ayant un outlier, mais refuse si cela
    dépasse `max_drop_percent` % du train. Le test est seulement ramené aux bornes.
    """
    method = _choice(params, "method", "clip", ("clip", "drop", "none"))
    if method == "none":
        return lambda frame, drop=False: frame.copy()
    factor = _parse_factor(params.get("factor", DEFAULT_IQR_FACTOR))
    numeric = train.select_dtypes(include="number").columns
    columns = params.get("columns") or list(numeric)
    if not isinstance(columns, list) or any(c not in numeric for c in columns):
        raise ValueError("Sélectionnez des attributs numériques pour les outliers.")
    bounds, _ = _bounds(train, columns, factor)

    if method == "drop":
        try:
            limit = float(params.get("max_drop_percent", DEFAULT_MAX_DROP_PERCENT))
        except (TypeError, ValueError):
            raise ValueError("La limite de suppression doit être un nombre.") from None
        if not 0 <= limit <= 100:
            raise ValueError("La limite de suppression doit être comprise entre 0 et 100 %.")
        n_drop = int(_outside(train, bounds).sum())
        pct = n_drop / len(train) * 100 if len(train) else 0.0
        if pct > limit:
            raise ValueError(
                f"Supprimer les outliers retirerait {n_drop} ligne(s), soit {pct:.1f} % du train "
                f"(limite : {limit:g} %). Choisissez « ramener aux bornes », augmentez le "
                "coefficient ou limitez-vous à certains attributs.")

    def apply(frame, drop=False):
        result = frame.copy()
        if method == "drop" and drop:
            result = result.loc[~_outside(result, bounds)]
        for col, (low, high) in bounds.items():
            result[col] = result[col].astype(float).clip(low, high)
        return result

    return apply


# ---------------------------------------------------------------------------
# Encodage
# ---------------------------------------------------------------------------
def _encoding(train, params):
    """Modalités apprises sur le train. Label : le code 0 est réservé aux
    modalités absentes du train. One-Hot : une modalité inconnue donne des zéros."""
    rules = params.get("encodings", {})
    if not isinstance(rules, dict):
        raise ValueError("Les encodages doivent être associés à des colonnes.")
    encoders = {}
    output_names = set(train.columns) - set(rules)
    # Ordre des colonnes du jeu, pas celui de la requête : le résultat (et l'arbre
    # entraîné ensuite) ne dépend pas de l'ordre dans lequel l'interface envoie les choix.
    ordered = [c for c in train.columns if c in rules] + [c for c in rules if c not in train]
    for col in ordered:
        method = rules[col]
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

    def apply(frame, drop=False):
        result = frame.drop(columns=list(encoders)).copy()
        for col, (method, levels, names) in encoders.items():
            if frame[col].isna().any():
                raise ValueError(f"Complétez les valeurs manquantes de « {col} » avant l'encodage.")
            values = frame[col].astype(str)
            if method == "label":
                codes = {level: i for i, level in enumerate(levels, start=1)}
                result[col] = values.map(codes).fillna(0).astype(int)
            else:
                indicators = {name: (values == level).astype(int)
                              for name, level in zip(names, levels)}
                result = pd.concat([result, pd.DataFrame(indicators, index=frame.index)], axis=1)
        return result

    return apply


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def _normalization(train, params):
    """Z-score ou Min-Max, appris sur le train (colonnes numériques reçues)."""
    method = _choice(params, "method", "zscore", ("zscore", "minmax"))
    columns = train.select_dtypes(include="number").columns
    if columns.empty:
        raise ValueError("Aucun attribut numérique à normaliser.")
    if train[columns].isna().all().any():
        raise ValueError("Retirez ou complétez les attributs entièrement vides dans le train.")
    scaler = StandardScaler() if method == "zscore" else MinMaxScaler()
    scaler.fit(train[columns])

    def apply(frame, drop=False):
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


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def for_prediction(name, apply):
    """Adapte une étape à une saisie isolée (page Prédire).

    `apply` ne supprime jamais de ligne par défaut ; le contrôle reste là par sécurité.
    """
    def transform_row(frame):
        result = apply(frame)
        if len(result) != len(frame):
            raise ValueError(f"Cette saisie est exclue par l'étape « {name} ». "
                             "Vérifiez les valeurs du formulaire.")
        return result

    return transform_row


def original_split(state):
    """Reconstruit le split d'origine depuis l'étape "split" de l'historique."""
    if state["X_train"] is None:
        raise ValueError("Séparez d'abord les données en train et test.")
    settings = next((e["params"] for e in state["history"] if e["step"] == "split"), None)
    if settings is None:
        raise ValueError("Étape de séparation introuvable dans l'historique.")
    return split_data(state["df"], state["target"],
                      train_ratio=float(settings.get("train_ratio", 0.8)),
                      random_state=int(settings.get("random_state", 42)),
                      stratify=bool(settings.get("stratify", True)))


def recipe(state):
    """Paramètres des étapes de transformation enregistrées dans l'historique."""
    return {entry["step"]: entry["params"] for entry in state["history"]
            if entry["step"] in TRANSFORMS}


def prepare(split, steps):
    """Applique `steps` ({nom: params}) dans l'ordre fixe de TRANSFORMS.

    Retourne ((X_train, X_test, y_train, y_test), {nom: apply}).
    Seul le train peut perdre des lignes ; y_train est réaligné.
    """
    train, test, y_train, y_test = split
    fitted = {}
    # Calculé avant l'encodage : les codes Label et les indicatrices One-Hot
    # gardent leur valeur.
    numeric_inputs = list(train.select_dtypes(include="number").columns)
    for name, fit in TRANSFORMS.items():
        if name not in steps:
            continue
        params = steps[name]
        if name == "normalization":
            apply = fit(train[numeric_inputs], params)
        else:
            apply = fit(train, params)
        train, test = apply(train, drop=True), apply(test)
        if train.empty or test.empty:
            raise ValueError(f"L'étape « {name} » rend le train ou le test vide.")
        fitted[name] = apply
    labels_train = y_train.loc[train.index]
    if steps and labels_train.nunique() < y_train.nunique():
        raise ValueError("La suppression des lignes élimine une classe entière du train.")
    return (train, test, labels_train, y_test.loc[test.index]), fitted