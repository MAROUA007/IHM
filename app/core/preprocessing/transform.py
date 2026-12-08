"""Transformations APRÈS la séparation train / test.

!! Tout ce qui s'apprend (médiane, moyenne, mode, bornes IQR, catégories,
min, max, écart-type) est calculé sur le TRAIN seulement, puis appliqué
au train ET au test. !!

Logique pure : aucun import Flask.

Convention : chaque fonction `xxx(X_train, X_test, ...)` ne modifie pas les
DataFrames reçus et retourne `(X_train, X_test, y_train, info)` où `info` vaut
`{"step", "params", "summary", "apply", "fitted"}` :
  - `apply(X)` rejoue l'étape sur une nouvelle saisie (page Prédiction) avec
    les paramètres appris ; elle ne retire jamais de ligne ;
  - `fitted` contient ce qui a été appris (stocké dans state["transformers"]).
y_train est renvoyé car supprimer des lignes du train doit aussi les retirer de y.
"""
import numpy as np
import pandas as pd

DEFAULT_IQR_FACTOR = 1.5
DEFAULT_MAX_DROP_PERCENT = 5.0
MAX_OUTLIER_EXAMPLES = 8


def _info(step, params, summary, apply, fitted):
    return {"step": step, "params": params, "summary": summary, "apply": apply, "fitted": fitted}


def numeric_features(X):
    return [c for c in X.columns
            if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]


def categorical_features(X):
    return [c for c in X.columns
            if not pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]


def _check_columns(X, columns, kind):
    unknown = [c for c in columns if c not in X.columns]
    if unknown:
        raise ValueError(f"Attributs introuvables : {', '.join(map(str, unknown))}")
    if kind == "numeric":
        bad = [c for c in columns if c not in numeric_features(X)]
        if bad:
            raise ValueError(f"Attributs non numériques : {', '.join(map(str, bad))}")


# ---------------------------------------------------------------------------
# 6. Valeurs manquantes
# ---------------------------------------------------------------------------
def _mode(s):
    m = s.dropna().mode()
    return m.iloc[0] if len(m) else None


def impute_missing(X_train, X_test, y_train, numeric_strategy="median", categorical_strategy="mode"):
    """Complète les valeurs manquantes.

    numeric_strategy : "median" | "mean" | "drop" ; categorical_strategy : "mode" | "drop".
    "drop" supprime les lignes du TRAIN seulement : on n'enlève jamais de lignes au
    test (l'évaluation doit porter sur les mêmes données). Le test et les saisies
    de prédiction sont donc complétés avec la médiane / le mode appris sur le train.
    """
    if numeric_strategy not in ("median", "mean", "drop"):
        raise ValueError("Stratégie numérique inconnue (median, mean ou drop).")
    if categorical_strategy not in ("mode", "drop"):
        raise ValueError("Stratégie catégorielle inconnue (mode ou drop).")

    num, cat = numeric_features(X_train), categorical_features(X_train)
    Xtr, Xte, ytr = X_train.copy(), X_test.copy(), y_train.copy()

    drop_cols = (num if numeric_strategy == "drop" else []) + (cat if categorical_strategy == "drop" else [])
    n_dropped = 0
    if drop_cols:
        keep = ~Xtr[drop_cols].isna().any(axis=1)
        n_dropped = int((~keep).sum())
        Xtr, ytr = Xtr[keep], ytr[keep]

    fill = {}
    for c in num:
        s = Xtr[c].dropna()
        if s.empty:
            continue
        fill[c] = float(s.mean() if numeric_strategy == "mean" else s.median())
    for c in cat:
        m = _mode(Xtr[c])
        if m is not None:
            fill[c] = m

    def apply(X):
        X = X.copy()
        for c, v in fill.items():
            if c in X.columns and X[c].isna().any():
                if isinstance(X[c].dtype, pd.CategoricalDtype) and v not in X[c].cat.categories:
                    X[c] = X[c].cat.add_categories([v])
                X[c] = X[c].fillna(v)
        return X

    n_train = int(Xtr.isna().sum().sum())
    n_test = int(Xte.isna().sum().sum())
    Xtr, Xte = apply(Xtr), apply(Xte)

    parts = []
    if n_dropped:
        parts.append(f"{n_dropped} ligne(s) du train supprimée(s)")
    parts.append(f"{n_train} valeur(s) complétée(s) dans le train, {n_test} dans le test")
    still = [c for c in Xtr.columns if Xtr[c].isna().any() or Xte[c].isna().any()]
    if still:
        parts.append(f"encore vides (aucune valeur dans le train) : {', '.join(map(str, still))}")
    params = {"numeric_strategy": numeric_strategy, "categorical_strategy": categorical_strategy}
    return Xtr, Xte, ytr, _info("missing", params, ". ".join(parts), apply, {"fill": fill})


# ---------------------------------------------------------------------------
# 7. Outliers (règle des boxplots : Q1 − k·IQR, Q3 + k·IQR)
# ---------------------------------------------------------------------------
def iqr_bounds(s, factor=DEFAULT_IQR_FACTOR):
    """Bornes de la règle des boxplots ; c'est aussi celle de la page Explorer."""
    s = pd.Series(s).dropna()
    if s.empty:
        return None
    q1, q3 = float(s.quantile(.25)), float(s.quantile(.75))
    iqr = q3 - q1
    return {"q1": q1, "q3": q3, "iqr": iqr, "low": q1 - factor * iqr, "high": q3 + factor * iqr}


def _outlier_mask(s, b):
    return (s < b["low"]) | (s > b["high"])


def detect_outliers(X_train, X_test=None, columns=None, factor=DEFAULT_IQR_FACTOR):
    """Ce que verrait le boxplot de chaque attribut : bornes (apprises sur le train),
    nombre de valeurs hors bornes dans le train et le test, exemples. Ne modifie rien."""
    factor = float(factor)
    if factor <= 0:
        raise ValueError("Le coefficient k doit être positif.")
    columns = list(columns) if columns else numeric_features(X_train)
    _check_columns(X_train, columns, "numeric")
    n = len(X_train)
    rows, any_mask = [], pd.Series(False, index=X_train.index)
    for c in columns:
        b = iqr_bounds(X_train[c], factor)
        if b is None:
            continue
        m = _outlier_mask(X_train[c], b)
        any_mask |= m
        values = X_train.loc[m, c].sort_values()
        examples = values.head(MAX_OUTLIER_EXAMPLES // 2).tolist() + \
            values.tail(MAX_OUTLIER_EXAMPLES // 2).tolist() if len(values) > MAX_OUTLIER_EXAMPLES \
            else values.tolist()
        n_test = int(_outlier_mask(X_test[c], b).sum()) if X_test is not None and c in X_test else None
        rows.append({"column": c, **{k: round(v, 4) for k, v in b.items()},
                     "n_train": int(m.sum()), "percent_train": round(m.mean() * 100, 1) if n else 0.0,
                     "n_test": n_test, "examples": [round(float(v), 4) for v in examples]})
    n_rows = int(any_mask.sum())
    return {"factor": factor, "columns": rows, "rows_with_outliers": n_rows,
            "percent_rows": round(n_rows / n * 100, 1) if n else 0.0}


def treat_outliers(X_train, X_test, y_train, method="clip", factor=DEFAULT_IQR_FACTOR,
                   columns=None, max_drop_percent=DEFAULT_MAX_DROP_PERCENT):
    """Traite les outliers avec des bornes apprises sur le train.

    clip : ramène aux bornes (train et test).
    drop : supprime les lignes du TRAIN qui ont au moins un outlier, mais refuse
           si cela dépasse `max_drop_percent` % du train. Le test n'est jamais
           amputé : ses outliers sont ramenés aux bornes.
    """
    if method not in ("clip", "drop", "none"):
        raise ValueError("Action inconnue (clip, drop ou none).")
    factor = float(factor)
    if factor <= 0:
        raise ValueError("Le coefficient k doit être positif.")
    columns = list(columns) if columns else numeric_features(X_train)
    _check_columns(X_train, columns, "numeric")
    params = {"method": method, "factor": factor, "columns": columns,
              "max_drop_percent": max_drop_percent}
    if method == "none" or not columns:
        return X_train, X_test, y_train, _info("outliers", params, "Outliers conservés", None, None)

    bounds = {c: b for c in columns if (b := iqr_bounds(X_train[c], factor)) is not None}

    def apply(X):
        X = X.copy()
        for c, b in bounds.items():
            if c in X.columns:
                X[c] = X[c].clip(b["low"], b["high"])
        return X

    Xtr, ytr = X_train, y_train
    n_test = sum(int(_outlier_mask(X_test[c], b).sum()) for c, b in bounds.items())
    if method == "drop":
        mask = pd.Series(False, index=X_train.index)
        for c, b in bounds.items():
            mask |= _outlier_mask(X_train[c], b)
        n_drop, n = int(mask.sum()), len(X_train)
        pct = n_drop / n * 100 if n else 0
        limit = float(max_drop_percent)
        if pct > limit:
            raise ValueError(f"Supprimer les outliers retirerait {n_drop} ligne(s), soit {pct:.1f} % du train "
                             f"(limite : {limit:g} %). Choisissez « ramener aux bornes », augmentez k "
                             "ou limitez-vous à certains attributs.")
        Xtr, ytr = X_train[~mask], y_train[~mask]
        summary = f"{n_drop} ligne(s) du train supprimée(s) ({pct:.1f} %), {n_test} valeur(s) du test ramenée(s) aux bornes"
    else:
        n_train = sum(int(_outlier_mask(X_train[c], b).sum()) for c, b in bounds.items())
        summary = f"{n_train} valeur(s) du train et {n_test} du test ramenée(s) aux bornes"

    return apply(Xtr), apply(X_test), ytr, _info("outliers", params, summary, apply, {"bounds": bounds})


# ---------------------------------------------------------------------------
# 8. Encodage
# ---------------------------------------------------------------------------
def encode(X_train, X_test, y_train, encodings):
    """encodings = {colonne: "onehot" | "label"}. Les modalités viennent du train :
    une modalité inconnue devient -1 (label) ou une ligne de zéros (one-hot)."""
    if not encodings:
        raise ValueError("Aucun attribut catégoriel à encoder.")
    _check_columns(X_train, list(encodings), None)
    bad = {c: m for c, m in encodings.items() if m not in ("onehot", "label")}
    if bad:
        raise ValueError(f"Encodage inconnu : {bad}")

    learned = {}
    for c, method in encodings.items():
        cats = pd.Series(X_train[c].dropna().astype(str).unique()).sort_values().tolist()
        learned[c] = {"method": method, "categories": cats}

    def apply(X):
        X = X.copy()
        for c, e in learned.items():
            if c not in X.columns:
                continue
            s = X[c].astype("object").where(X[c].notna(), None)
            s = s.map(lambda v: v if v is None else str(v))
            if e["method"] == "label":
                codes = {v: i for i, v in enumerate(e["categories"])}
                X[c] = s.map(lambda v: np.nan if v is None else codes.get(v, -1)).astype(float)
            else:
                pos = X.columns.get_loc(c)
                dummies = pd.DataFrame({f"{c}_{v}": (s == v).astype(int) for v in e["categories"]},
                                       index=X.index)
                if s.isna().any():
                    dummies = dummies.astype(float)
                    dummies.loc[s.isna()] = np.nan
                X = pd.concat([X.iloc[:, :pos], dummies, X.iloc[:, pos + 1:]], axis=1)
        return X

    created = [f"{c}_{v}" for c, e in learned.items() if e["method"] == "onehot" for v in e["categories"]]
    labels = [c for c, e in learned.items() if e["method"] == "label"]
    parts = []
    if labels:
        parts.append(f"Label : {', '.join(labels)}")
    if created:
        parts.append(f"One-Hot : {len(created)} colonne(s) créée(s)")
    fitted = {"encodings": learned, "created": created + labels}
    return apply(X_train), apply(X_test), y_train, _info("encoding", {"encodings": encodings},
                                                       ". ".join(parts), apply, fitted)


# ---------------------------------------------------------------------------
# 9. Normalisation
# ---------------------------------------------------------------------------
def normalize(X_train, X_test, y_train, method="zscore", exclude=()):
    """Z-score ou Min-Max sur les attributs numériques (sauf `exclude`, les colonnes encodées)."""
    if method not in ("zscore", "minmax"):
        raise ValueError("Méthode inconnue (zscore ou minmax).")
    columns = [c for c in numeric_features(X_train) if c not in set(exclude)]
    if not columns:
        raise ValueError("Aucun attribut numérique à normaliser.")

    stats = {}
    for c in columns:
        s = X_train[c].astype(float)
        if method == "zscore":
            a, d = float(s.mean()), float(s.std(ddof=0))
        else:
            a, d = float(s.min()), float(s.max() - s.min())
        stats[c] = (a, d if d and not np.isnan(d) else 1.0)

    def apply(X):
        X = X.copy()
        for c, (a, d) in stats.items():
            if c in X.columns:
                X[c] = (X[c].astype(float) - a) / d
        return X

    name = "Z-score" if method == "zscore" else "Min-Max"
    return apply(X_train), apply(X_test), y_train, _info(
        "normalization", {"method": method}, f"{name} sur {len(columns)} attribut(s), appris sur le train",
        apply, {"method": method, "stats": stats})
