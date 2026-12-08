"""Exploration / visualisation du dataset.

Logique pure : aucun import Flask. Chaque fonction reçoit un DataFrame et
retourne des structures JSON-compatibles (dict, list) afin que les routes
puissent faire `jsonify(...)` directement.

Les figures sont renvoyées au format Plotly (dict {data, layout}) :
côté JS, `Plotly.newPlot(div, fig.data, fig.layout)`.
"""
import base64
import json

import numpy as np
import pandas as pd
import plotly.express as px


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def _decode_arrays(node):
    """Plotly >= 6 encode les tableaux numpy en base64 ({"dtype", "bdata"}) ;
    on les remet en listes ordinaires pour que n'importe quelle version de
    plotly.js (CDN du projet) sache les lire."""
    if isinstance(node, dict):
        if "bdata" in node and "dtype" in node:
            arr = np.frombuffer(base64.b64decode(node["bdata"]), dtype=np.dtype(node["dtype"]))
            if "shape" in node:
                arr = arr.reshape([int(n) for n in str(node["shape"]).split(",")])
            return [_clean(v) for v in arr.tolist()] if arr.ndim == 1 else \
                [[_clean(v) for v in row] for row in arr.tolist()]
        return {k: _decode_arrays(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_decode_arrays(v) for v in node]
    return node


def _fig_to_dict(fig):
    """Convertit une figure Plotly en dict JSON-safe (numpy -> listes)."""
    fig.update_layout(margin=dict(l=40, r=20, t=50, b=40), template="plotly_white")
    return _decode_arrays(json.loads(fig.to_json()))


def _clean(value):
    """Rend une valeur numpy / NaN sérialisable en JSON."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else round(float(value), 4)
    if isinstance(value, (str, bool)):
        return value
    if pd.isna(value):
        return None
    return value


def numeric_columns(df):
    return df.select_dtypes(include="number").columns.tolist()


def categorical_columns(df):
    return df.select_dtypes(exclude="number").columns.tolist()


# ---------------------------------------------------------------------------
# Informations générales
# ---------------------------------------------------------------------------
def get_shape(df):
    return {"rows": int(df.shape[0]), "cols": int(df.shape[1])}


def get_types(df):
    """Type de chaque colonne + séparation numérique / catégoriel."""
    return {
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "numeric": numeric_columns(df),
        "categorical": categorical_columns(df),
    }


def get_info(df):
    """Équivalent de df.info() : une ligne par colonne."""
    n = len(df)
    columns = []
    for col in df.columns:
        s = df[col]
        columns.append({
            "name": col,
            "dtype": str(s.dtype),
            "non_null": int(s.notna().sum()),
            "missing": int(s.isna().sum()),
            "missing_pct": round(100 * s.isna().sum() / n, 2) if n else 0.0,
            "unique": int(s.nunique(dropna=True)),
        })
    return {
        **get_shape(df),
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
        "duplicates": int(df.duplicated().sum()),
        "columns": columns,
    }


def get_head(df, n=10):
    """Premières lignes (valeurs manquantes -> None)."""
    head = df.head(n)
    rows = [[_clean(v) for v in row] for row in head.itertuples(index=False)]
    return {"columns": df.columns.tolist(), "rows": rows}


# ---------------------------------------------------------------------------
# Statistiques
# ---------------------------------------------------------------------------
def describe_numeric(df):
    """count, mean, std, min, quartiles, max + skewness, pour chaque colonne numérique."""
    cols = numeric_columns(df)
    if not cols:
        return {}
    desc = df[cols].describe().T
    desc["skew"] = df[cols].skew()
    return {col: {k: _clean(v) for k, v in row.items()} for col, row in desc.iterrows()}


def five_number_summary(df):
    """Les 5 nombres de chaque colonne numérique : min, Q1, médiane, Q3, max (+ IQR)."""
    out = {}
    for col in numeric_columns(df):
        s = df[col].dropna()
        if s.empty:
            continue
        q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
        out[col] = {"min": _clean(s.min()), "q1": _clean(q1), "median": _clean(med),
                    "q3": _clean(q3), "max": _clean(s.max()), "iqr": _clean(q3 - q1)}
    return out


def describe_categorical(df, top=10):
    """Effectifs et fréquences de chaque colonne non numérique."""
    out = {}
    for col in categorical_columns(df):
        counts = df[col].value_counts(dropna=False).head(top)
        out[col] = {
            "unique": int(df[col].nunique(dropna=True)),
            "values": [{"value": _clean(v), "count": int(c),
                        "pct": round(100 * c / len(df), 2)}
                       for v, c in counts.items()],
        }
    return out


def missing_summary(df):
    """Valeurs manquantes par colonne (uniquement les colonnes concernées)."""
    n = len(df)
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    return [{"column": c, "missing": int(v), "pct": round(100 * v / n, 2)}
            for c, v in miss.items()]


def class_distribution(df, target):
    """Répartition de la cible (utile pour repérer un déséquilibre de classes)."""
    counts = df[target].value_counts(dropna=False)
    return [{"class": _clean(k), "count": int(v), "pct": round(100 * v / len(df), 2)}
            for k, v in counts.items()]


def correlation_matrix(df, method="pearson"):
    """Matrice de corrélation des colonnes numériques (pearson / spearman / kendall)."""
    cols = numeric_columns(df)
    if len(cols) < 2:
        return {"columns": cols, "matrix": []}
    corr = df[cols].corr(method=method)
    return {"columns": cols,
            "matrix": [[_clean(v) for v in row] for row in corr.values]}


def top_correlations(df, k=10, method="pearson"):
    """Les k paires de variables numériques les plus corrélées (valeur absolue)."""
    cols = numeric_columns(df)
    if len(cols) < 2:
        return []
    corr = df[cols].corr(method=method)
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            v = corr.loc[a, b]
            if not np.isnan(v):
                pairs.append({"var1": a, "var2": b, "corr": round(float(v), 4)})
    return sorted(pairs, key=lambda p: abs(p["corr"]), reverse=True)[:k]


# ---------------------------------------------------------------------------
# Graphiques (figures Plotly sérialisées)
# ---------------------------------------------------------------------------
def histogram(df, column, bins=30, color=None):
    """Histogramme d'une colonne numérique (coloré par `color` si fourni)."""
    data = df.copy()
    if color:
        data[color] = data[color].astype(str)
    fig = px.histogram(data, x=column, nbins=bins, color=color,
                       title=f"Distribution de {column}", barmode="overlay",
                       opacity=0.75 if color else 1.0)
    return _fig_to_dict(fig)


def boxplot(df, column, by=None):
    """Boxplot d'une colonne numérique, éventuellement groupé par `by`."""
    data = df.copy()
    if by:
        data[by] = data[by].astype(str)
    fig = px.box(data, y=column, x=by, color=by, points="outliers",
                 title=f"Boxplot de {column}" + (f" par {by}" if by else ""))
    return _fig_to_dict(fig)


def bar_counts(df, column):
    """Diagramme en barres des effectifs d'une colonne catégorielle."""
    counts = df[column].astype(str).value_counts(dropna=False).reset_index()
    counts.columns = [column, "count"]
    fig = px.bar(counts, x=column, y="count", text="count",
                 title=f"Effectifs de {column}")
    return _fig_to_dict(fig)


def scatter(df, x, y, color=None):
    """Nuage de points entre deux colonnes numériques."""
    data = df.copy()
    if color:
        data[color] = data[color].astype(str)
    fig = px.scatter(data, x=x, y=y, color=color, opacity=0.7,
                     title=f"{y} en fonction de {x}")
    return _fig_to_dict(fig)


# Dégradé bleu -> gris -> rouge, équivalent du cmap "coolwarm" de matplotlib.
_COOLWARM = [[0.0, "#3b4cc0"], [0.25, "#8db0fe"], [0.5, "#dddddd"],
             [0.75, "#f4987a"], [1.0, "#b40426"]]


def correlation_heatmap(df, method="pearson"):
    """Heatmap annotée de la matrice de corrélation (équivalent de sns.heatmap(corr, annot=True, cmap="coolwarm")).

    Proche de +1 ou -1 = forte corrélation ; proche de 0 = pas de lien linéaire.
    """
    corr = df[numeric_columns(df)].corr(method=method)
    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1,
                    color_continuous_scale=_COOLWARM, aspect="auto",
                    title="Matrice de corrélation")
    return _fig_to_dict(fig)


def missing_bar(df):
    """Barres du % de valeurs manquantes par colonne (None s'il n'y en a pas)."""
    data = pd.DataFrame(missing_summary(df))
    if data.empty:
        return None
    fig = px.bar(data, x="column", y="pct", text="missing",
                 title="Valeurs manquantes (%)", labels={"pct": "% manquant"})
    return _fig_to_dict(fig)


def all_histograms(df, bins=30, color=None):
    """Un histogramme par colonne numérique : {colonne: figure Plotly}."""
    return {c: histogram(df, c, bins=bins, color=color)
            for c in numeric_columns(df) if c != color}


def all_boxplots(df, by=None):
    """Un boxplot par colonne numérique : {colonne: figure Plotly}."""
    return {c: boxplot(df, c, by=by) for c in numeric_columns(df) if c != by}


# ---------------------------------------------------------------------------
# Rapport complet (un seul appel pour remplir la page Explorer)
# ---------------------------------------------------------------------------
def full_report(df, target=None):
    report = {
        "info": get_info(df),
        "types": get_types(df),
        "head": get_head(df),
        "numeric_stats": describe_numeric(df),
        "five_numbers": five_number_summary(df),
        "categorical_stats": describe_categorical(df),
        "missing": missing_summary(df),
        "top_correlations": top_correlations(df),
    }
    if target is not None and target in df.columns:
        report["class_distribution"] = class_distribution(df, target)
    return report


MAX_DUP_ROWS = 200


def overview(df, n_head=5):
    head = df.head(n_head)
    dtypes = [{
        "column": c,
        "dtype": str(df[c].dtype),
        "non_null": int(df[c].notna().sum()),
        "unique": int(df[c].nunique(dropna=True)),
    } for c in df.columns]

    dup_mask = df.duplicated()
    # Toutes les occurrences (pas seulement les copies), regroupées, avec leur n° de ligne.
    involved = df[df.duplicated(keep=False)]
    if len(involved):
        key = pd.util.hash_pandas_object(involved, index=False)
        involved = involved.assign(_k=key.values, _i=range(len(involved))) \
            .sort_values(["_k", "_i"]).drop(columns=["_k", "_i"])
    dups = involved.head(MAX_DUP_ROWS)
    first = ~dups.duplicated(keep="first")

    n = len(df)
    missing = [{
        "column": c,
        "count": int(k),
        "percent": round(k / n * 100, 1) if n else 0.0,
    } for c, k in df.isna().sum().items()]

    return {
        "head": {"columns": head.columns.tolist(), "rows": head.values.tolist()},
        "dtypes": dtypes,
        "duplicates": {"count": int(dup_mask.sum()), "involved": int(len(involved)),
                       "columns": ["ligne", *df.columns.tolist()],
                       "rows": [[int(i) + 1 if isinstance(i, (int, np.integer)) else str(i), *row]
                                for i, row in zip(dups.index, dups.values.tolist())],
                       "is_copy": (~first).tolist()},
        "missing": missing,
        "stats": five_numbers(df),
    }


def five_numbers(df):
    return [{
        "column": c,
        "min": s["min"], "q1": s["25%"], "median": s["50%"], "q3": s["75%"], "max": s["max"],
        "mean": s["mean"], "std": s["std"],
    } for c, s in describe_numeric(df).items()]


def _check_numeric(df, column):
    if column not in df.columns:
        raise ValueError(f"Attribut inconnu : {column}")
    if column not in numeric_columns(df):
        raise ValueError(f"« {column} » n'est pas numérique.")


MAX_BINS = 60
MAX_CATEGORIES = 30


def _is_numeric(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def distribution(df, column, bins=None):
    """Données d'un graphique de distribution, tracé côté navigateur (Chart.js).

    Numérique : histogramme (`bins` = nombre d'intervalles, None = automatique,
    règle de numpy « auto » : max(Sturges, Freedman-Diaconis)).
    Catégoriel : effectif de chaque modalité (les plus rares regroupées en « autres »).
    """
    if column not in df.columns:
        raise ValueError(f"Attribut inconnu : {column}")
    s = df[column]
    missing = int(s.isna().sum())
    values = s.dropna()
    if values.empty:
        raise ValueError(f"« {column} » ne contient aucune valeur.")

    if _is_numeric(s):
        v = values.astype(float).to_numpy()
        if bins:
            edges = np.histogram_bin_edges(v, bins=max(2, min(int(bins), 200)))
        else:
            edges = np.histogram_bin_edges(v, bins="auto")
            if len(edges) - 1 > MAX_BINS:
                edges = np.histogram_bin_edges(v, bins=MAX_BINS)
        counts, edges = np.histogram(v, bins=edges)
        return {"column": column, "kind": "numeric", "edges": [float(e) for e in edges],
                "counts": counts.tolist(), "n": int(len(v)), "missing": missing,
                "auto": not bins}

    vc = values.astype(str).value_counts()
    labels, counts = vc.index.tolist(), vc.tolist()
    if len(labels) > MAX_CATEGORIES:
        rest = sum(counts[MAX_CATEGORIES - 1:])
        labels = labels[:MAX_CATEGORIES - 1] + [f"autres ({len(vc) - MAX_CATEGORIES + 1})"]
        counts = counts[:MAX_CATEGORIES - 1] + [rest]
    return {"column": column, "kind": "categorical", "labels": labels, "counts": counts,
            "n": int(len(values)), "missing": missing, "distinct": int(len(vc))}


def box_data(df, column, factor=1.5):
    """Les nombres d'un boxplot + la liste des outliers (même règle que le prétraitement)."""
    from app.core.preprocessing.transform import iqr_bounds

    _check_numeric(df, column)
    s = df[column].dropna().astype(float)
    b = iqr_bounds(s, factor)
    if b is None:
        raise ValueError(f"« {column} » ne contient aucune valeur.")
    inside = s[(s >= b["low"]) & (s <= b["high"])]
    out = s[(s < b["low"]) | (s > b["high"])].sort_values()
    return {
        "column": column, "factor": factor, "n": int(len(s)),
        "min": float(s.min()), "max": float(s.max()), "median": float(s.median()),
        **{k: float(v) for k, v in b.items()},
        "whisker_low": float(inside.min()) if len(inside) else b["q1"],
        "whisker_high": float(inside.max()) if len(inside) else b["q3"],
        "outliers": [{"row": int(i) + 1 if isinstance(i, (int, np.integer)) else str(i),
                      "value": float(v)} for i, v in out.items()],
    }


def correlation(df, method="pearson"):
    if method not in ("pearson", "spearman"):
        raise ValueError("Méthode de corrélation inconnue.")
    cols = numeric_columns(df)
    if len(cols) < 2:
        raise ValueError("Il faut au moins deux attributs numériques.")
    corr = df[cols].corr(method=method).fillna(0.0)
    return {"columns": cols, "matrix": corr.round(3).values.tolist()}


def category_counts(df, column):
    if column not in df.columns:
        raise ValueError(f"Attribut inconnu : {column}")
    vc = df[column].value_counts(dropna=True)
    return {
        "column": column,
        "values": [{"value": str(v), "count": int(k)} for v, k in vc.items()],
        "missing": int(df[column].isna().sum()),
    }
