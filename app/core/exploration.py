import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BLUE, SKY, NAVY = "#2f6fdf", "#8ccbf7", "#0d2147"
MAX_DUP_ROWS = 200


def numeric_columns(df):
    return df.select_dtypes(include="number").columns.tolist()


def overview(df, n_head=5):
    head = df.head(n_head)
    dtypes = [{
        "column": c,
        "dtype": str(df[c].dtype),
        "non_null": int(df[c].notna().sum()),
        "unique": int(df[c].nunique(dropna=True)),
    } for c in df.columns]

    dup_mask = df.duplicated()
    dups = df[dup_mask].head(MAX_DUP_ROWS)

    n = len(df)
    missing = [{
        "column": c,
        "count": int(k),
        "percent": round(k / n * 100, 1) if n else 0.0,
    } for c, k in df.isna().sum().items()]

    return {
        "head": {"columns": head.columns.tolist(), "rows": head.values.tolist()},
        "dtypes": dtypes,
        "duplicates": {"count": int(dup_mask.sum()), "columns": df.columns.tolist(),
                       "rows": dups.values.tolist()},
        "missing": missing,
        "stats": five_numbers(df),
    }


def five_numbers(df):
    cols = numeric_columns(df)
    if not cols:
        return []
    d = df[cols].describe().T
    return [{
        "column": c,
        "min": d.at[c, "min"], "q1": d.at[c, "25%"], "median": d.at[c, "50%"],
        "q3": d.at[c, "75%"], "max": d.at[c, "max"],
        "mean": d.at[c, "mean"], "std": d.at[c, "std"],
    } for c in cols]


def _check_numeric(df, column):
    if column not in df.columns:
        raise ValueError(f"Attribut inconnu : {column}")
    if column not in numeric_columns(df):
        raise ValueError(f"« {column} » n'est pas numérique.")


def plot_hist(df, column, bins=10):
    _check_numeric(df, column)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(df[column].dropna(), bins=max(2, int(bins)), color=BLUE, edgecolor="white")
    ax.set_title(f"Histogramme de {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Effectif")
    ax.grid(axis="y", alpha=.3)
    return fig


def plot_catdist(df, column):
    if column not in df.columns:
        raise ValueError(f"Attribut inconnu : {column}")
    counts = df[column].value_counts(dropna=True)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(counts.index.astype(str), counts.values, color=BLUE)
    ax.set_title(f"Distribution de {column} ({len(counts)} valeurs distinctes)")
    ax.set_ylabel("Effectif")
    ax.tick_params(axis="x", rotation=45 if len(counts) > 6 else 0)
    ax.grid(axis="y", alpha=.3)
    return fig


def plot_box(df, column):
    _check_numeric(df, column)
    s = df[column].dropna()
    q1, q3 = s.quantile(.25), s.quantile(.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((s < lo) | (s > hi)).sum())

    fig, ax = plt.subplots(figsize=(7, 3))
    sns.boxplot(x=s, ax=ax, color=SKY, linecolor=NAVY,
                flierprops={"markerfacecolor": NAVY, "markeredgecolor": NAVY})
    ax.set_title(f"Boxplot de {column} : {n_out} outlier(s) hors [{lo:.2f} ; {hi:.2f}]")
    ax.set_xlabel(f"Q1 = {q1:.2f}   médiane = {s.median():.2f}   Q3 = {q3:.2f}   IQR = {iqr:.2f}")
    return fig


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
