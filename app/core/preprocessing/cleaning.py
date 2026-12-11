"""Nettoyage global du dataset.

!! À appliquer AVANT la séparation train / test !!
Ici on ne fait que des opérations qui n'apprennent aucune statistique
(doublons, libellés incohérents, types, colonnes inutiles). Valeurs
manquantes, outliers, encodage et normalisation sont dans `transform.py`.

Logique pure : aucun import Flask.

Convention : chaque fonction `xxx(df, ...)` ne modifie pas le DataFrame reçu
et retourne `(df_nettoyé, info)`. `info` est un dict
`{"step": <nom>, "params": {...}, "summary": "..."}` que la route peut passer
à `history.add_step(state, info)` : `params` contient tout ce qu'il faut
pour rejouer l'étape sur une nouvelle saisie (page Prédiction).
"""
import re

import numpy as np

import pandas as pd

# Valeurs interprétées comme booléennes (comparées après strip + minuscules).
_TRUE_TOKENS = {"1", "1.0", "yes", "y", "true", "t", "oui", "o", "vrai"}
_FALSE_TOKENS = {"0", "0.0", "no", "n", "false", "f", "non", "faux"}

_CONVERTIBLE = {"int", "float", "str", "category", "bool", "datetime"}


def _info(step, params, summary):
    return {"step": step, "params": params, "summary": summary}


def _text_columns(df):
    """Colonnes de libellés (texte / catégories) : ni numériques, ni booléennes, ni dates."""
    return [c for c in df.columns
            if not pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])
            and not pd.api.types.is_datetime64_any_dtype(df[c])]


def _norm(value):
    """strip + espaces multiples réduits ; les NaN restent NaN."""
    if pd.isna(value):
        return value
    return re.sub(r"\s+", " ", str(value)).strip()


# ---------------------------------------------------------------------------
# 1. Doublons
# ---------------------------------------------------------------------------
def count_duplicates(df):
    return int(df.duplicated().sum())


def remove_duplicates(df, subset=None, keep="first"):
    """Supprime les lignes dupliquées (sur `subset` si fourni, sinon toutes les colonnes)."""
    before = len(df)
    out = df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
    removed = before - len(out)
    return out, _info("remove_duplicates", {"subset": subset, "keep": keep},
                      f"{removed} doublon(s) supprimé(s)")


# ---------------------------------------------------------------------------
# 2. Incohérences catégorielles
# ---------------------------------------------------------------------------
def suggest_category_mapping(df, columns=None):
    """Détecte les libellés incohérents et propose un mapping {colonne: {ancien: nouveau}}.

    Deux cas traités :
      - espaces parasites / différences de casse ("Male", " male", "MALE") ;
      - colonnes booléennes écrites de plusieurs façons ("yes", "no", "1", "0").
    Rien n'est modifié : c'est à l'utilisateur de valider (voir `harmonize_categories`).
    """
    columns = columns if columns is not None else _text_columns(df)
    suggestions = {}

    for col in columns:
        raw = df[col].dropna()
        if raw.empty:
            continue
        values = raw.astype(str)
        counts = values.value_counts()
        mapping = {}

        # --- cas booléen : toutes les valeurs sont des jetons vrai/faux ---
        tokens = {v: _norm(v).lower() for v in counts.index}
        if all(t in _TRUE_TOKENS | _FALSE_TOKENS for t in tokens.values()):
            labels = {}
            for is_true, group in ((True, _TRUE_TOKENS), (False, _FALSE_TOKENS)):
                present = [v for v in counts.index if tokens[v] in group]
                words = [v for v in present if not tokens[v].replace(".", "").isdigit()]
                # libellé cible : le texte le plus fréquent, sinon "1" / "0"
                labels[is_true] = (_norm(words[0]).lower() if words
                                   else ("1" if is_true else "0"))
            for v in counts.index:
                target = labels[tokens[v] in _TRUE_TOKENS]
                if v != target:
                    mapping[v] = target

        # --- cas général : variantes de casse / d'espaces ---
        else:
            groups = {}
            for v in counts.index:
                groups.setdefault(_norm(v).lower(), []).append(v)
            for variants in groups.values():
                canonical = _norm(variants[0])      # variante la plus fréquente
                for v in variants:
                    if v != canonical:
                        mapping[v] = canonical

        if mapping:
            suggestions[col] = mapping
    return suggestions


def harmonize_categories(df, mapping=None, columns=None):
    """Applique un mapping {colonne: {ancien: nouveau}} aux colonnes catégorielles.

    Sans `mapping`, applique automatiquement `suggest_category_mapping`.
    Les espaces parasites sont aussi retirés sur les colonnes concernées.
    """
    out = df.copy()
    if mapping is None:
        mapping = suggest_category_mapping(df, columns)

    changed = 0
    for col, col_map in mapping.items():
        if col not in out.columns:
            continue
        as_text = out[col].map(lambda v: v if pd.isna(v) else str(v)).astype("object")
        new = as_text.map(lambda v: v if pd.isna(v) else col_map.get(v, _norm(v))).astype("object")
        changed += int((new.fillna("§") != as_text.fillna("§")).sum())
        out[col] = new
    return out, _info("harmonize_categories", {"mapping": mapping},
                      f"{changed} valeur(s) harmonisée(s) dans {len(mapping)} colonne(s)")


# ---------------------------------------------------------------------------
# 3. Conversion de types
# ---------------------------------------------------------------------------
def _convert_series(s, kind):
    #changer à cause du tableau détaillé dans la matrice de confusion
    if kind in ("int", "float"):
        if not pd.api.types.is_numeric_dtype(s):
            text = s.astype("string").str.strip()
            text = text.str.replace(r"""^(["'])(.*)\1$""", r"\2", regex=True)
            text = text.str.strip()
            s = text.mask(text.eq(""))

        numeric = pd.to_numeric(s, errors="raise")

        if kind == "float":
            return numeric.astype("float64")

        values = numeric.dropna()
        if (values % 1 != 0).any():
            raise ValueError("La colonne contient une valeur non entière.")

        # Int64 accepte aussi les valeurs manquantes.
        return numeric.astype("Int64")
    if kind == "str":
        return s.astype("str").where(s.notna(), None)
    if kind == "category":
        return s.astype("category")
    if kind == "bool":
        tokens = s.map(lambda v: v if pd.isna(v) else str(v).strip().lower())
        unknown = set(tokens.dropna()) - _TRUE_TOKENS - _FALSE_TOKENS
        if unknown:
            raise ValueError(f"valeurs non convertibles en booléen : {sorted(unknown)}")
        return tokens.map(lambda v: v if pd.isna(v) else v in _TRUE_TOKENS)
    if kind == "datetime":
        return pd.to_datetime(s, errors="raise")
    raise ValueError(f"type inconnu : {kind}")


def convert_types(df, types):
    """Convertit des colonnes : `types = {"smokes": "bool", "age": "float"}`.

    Types possibles : int, float, str, category, bool, datetime.
    Lève ValueError (message clair) si une conversion est impossible,
    sans modifier le DataFrame d'origine.
    """
    out = df.copy()
    for col, kind in types.items():
        if col not in out.columns:
            raise ValueError(f"colonne introuvable : {col}")
        if kind not in _CONVERTIBLE:
            raise ValueError(f"type '{kind}' non supporté (choix : {sorted(_CONVERTIBLE)})")
        try:
            out[col] = _convert_series(out[col], kind)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"conversion de '{col}' en {kind} impossible : {exc}") from exc
    return out, _info("convert_types", {"types": types},
                      f"{len(types)} colonne(s) convertie(s)")


# ---------------------------------------------------------------------------
# 3 bis. Nombres écrits en texte : '8888', (8888), "1 234,5", 12 %
# ---------------------------------------------------------------------------
_WRAPPERS = re.compile(r"""^[\s'"`«»“”‘’(\[{]+|[\s'"`«»“”‘’)\]}]+$""")
_SPACES = re.compile(r"[\s  ]+")
_DECIMAL_COMMA = re.compile(r"^[+-]?\d+,\d+$")
_THOUSANDS_COMMA = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")


def _clean_number_text(value):
    """'8888' -> 8888, (8888) -> 8888, "1 234,5" -> 1234.5, "12 %" -> 12 ; sinon le texte nettoyé."""
    if pd.isna(value):
        return value
    v = _WRAPPERS.sub("", str(value))
    v = _SPACES.sub("", v)
    if v.endswith("%"):
        v = v[:-1]
    if _THOUSANDS_COMMA.match(v):
        v = v.replace(",", "")
    elif _DECIMAL_COMMA.match(v):
        v = v.replace(",", ".")
    return v


def suggest_numeric_text(df, target=None, threshold=0.8):
    """Colonnes texte dont au moins `threshold` des valeurs sont des nombres une fois
    retirés guillemets, parenthèses, espaces et « % ». Ne modifie rien."""
    out = []
    for col in _text_columns(df):
        if col == target:
            continue
        raw = df[col].dropna()
        if raw.empty:
            continue
        cleaned = raw.map(_clean_number_text)
        parsed = pd.to_numeric(cleaned, errors="coerce")
        ok = parsed.notna()
        ratio = ok.mean()
        if ratio < threshold:
            continue
        changed = raw[ok & (raw.astype(str) != cleaned.astype(str))]
        out.append({
            "column": col,
            "percent_numeric": round(ratio * 100, 1),
            "n_invalid": int((~ok).sum()),
            "invalid_examples": sorted(set(map(str, raw[~ok])))[:5],
            "examples": [{"before": str(v), "after": float(parsed[i])}
                         for i, v in changed.head(5).items()],
        })
    return out


def convert_numeric_text(df, columns):
    """Convertit en nombres les colonnes données ; ce qui n'est pas un nombre devient manquant."""
    unknown = [c for c in columns if c not in df.columns]
    if unknown:
        raise ValueError(f"colonnes introuvables : {unknown}")
    out = df.copy()
    lost = {}
    for col in columns:
        before = out[col].notna()
        new = pd.to_numeric(out[col].map(_clean_number_text), errors="coerce")
        n_lost = int((before & new.isna()).sum())
        if n_lost:
            lost[col] = n_lost
        if pd.api.types.is_float_dtype(new) and (new.dropna() % 1 == 0).all():
            new = new.astype("Int64") if new.isna().any() else new.astype("int64")
        out[col] = new
    summary = f"{len(columns)} colonne(s) converties en nombres"
    if lost:
        summary += " ; devenues manquantes (non numériques) : " + \
                   ", ".join(f"{c} ({n})" for c, n in lost.items())
    return out, _info("convert_numeric_text", {"columns": list(columns)}, summary)


# ---------------------------------------------------------------------------
# 4. Colonnes inutiles
# ---------------------------------------------------------------------------
def suggest_useless_columns(df, target=None, missing_threshold=0.6):
    """Repère les colonnes probablement inutiles : {colonne: raison}.

    - constante (une seule valeur) ou entièrement vide ;
    - identifiant probable (entier / texte avec une valeur unique par ligne) ;
    - plus de `missing_threshold` (60 % par défaut) de valeurs manquantes.
    La cible n'est jamais proposée.
    """
    n = len(df)
    out = {}
    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        nunique = s.nunique(dropna=True)
        if nunique == 0:
            out[col] = "colonne vide"
        elif nunique == 1:
            out[col] = "valeur constante"
        elif s.isna().mean() > missing_threshold:
            out[col] = f"plus de {int(missing_threshold * 100)} % de valeurs manquantes"
        elif n > 1 and nunique == n and not pd.api.types.is_float_dtype(s):
            out[col] = "identifiant probable (valeur unique par ligne)"
        elif re.fullmatch(r"(?i)(id|index|unnamed: ?\d+)", str(col).strip()):
            out[col] = "nom de colonne de type identifiant / index"
    return out


def drop_columns(df, columns, target=None):
    """Supprime les colonnes demandées (refuse de supprimer la cible)."""
    if target is not None and target in columns:
        raise ValueError(f"impossible de supprimer la colonne cible '{target}'")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"colonnes introuvables : {missing}")
    out = df.drop(columns=list(columns))
    return out, _info("drop_columns", {"columns": list(columns)},
                      f"{len(columns)} colonne(s) supprimée(s)")


# ---------------------------------------------------------------------------
# Nettoyage automatique (bouton « Nettoyer »)
# ---------------------------------------------------------------------------
def clean_dataset(df, target=None, drop_dupes=True, fix_categories=True,
                  drop_useless=True):
    """Enchaîne doublons -> catégories -> colonnes inutiles.

    Retourne (df_propre, steps) où `steps` est la liste des `info` de chaque
    étape réellement appliquée (prête pour l'historique).
    """
    steps = []
    out = df

    if drop_dupes and count_duplicates(out):
        out, info = remove_duplicates(out)
        steps.append(info)

    if fix_categories:
        mapping = suggest_category_mapping(out)
        if mapping:
            out, info = harmonize_categories(out, mapping)
            steps.append(info)

    if drop_useless:
        useless = suggest_useless_columns(out, target=target)
        if useless:
            out, info = drop_columns(out, list(useless), target=target)
            info["params"]["reasons"] = useless
            steps.append(info)

    return out, steps


def replay_step(df, step):
    """Rejoue une étape de nettoyage (`info` de l'historique) sur de nouvelles données.

    Utilisé par la page Prédiction : jamais de recalcul, on réapplique les
    paramètres mémorisés. Les doublons ne concernent pas une saisie isolée.
    """
    name, params = step["step"], step["params"]
    if name == "harmonize_categories":
        return harmonize_categories(df, params["mapping"])[0]
    if name == "convert_types":
        cols = {c: k for c, k in params["types"].items() if c in df.columns}
        return convert_types(df, cols)[0]
    if name == "drop_columns":
        return df.drop(columns=[c for c in params["columns"] if c in df.columns])
    return df

def optimize_types(df, target=None):
    before = df.memory_usage(deep=True).sum() / 1024
    out = df.copy()
    changes = []
    for col in out.columns:
        if col == target:
            continue
        s = out[col]
        old = str(s.dtype)
        if pd.api.types.is_bool_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype):
            continue
        if pd.api.types.is_integer_dtype(s):
            new = pd.to_numeric(s, downcast="integer")
        elif pd.api.types.is_float_dtype(s):
            new = pd.to_numeric(s, downcast="float")
            # float32 arrondit 7.8 en 7.80000019 : on ne réduit que si aucune valeur ne change.
            if not np.array_equal(new.to_numpy(dtype="float64"), s.to_numpy(dtype="float64"), equal_nan=True):
                continue
        elif not pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) <= max(1, len(s) // 2):
            new = s.astype("category")
        else:
            continue
        if str(new.dtype) != old:
            out[col] = new
            changes.append({"column": col, "before": old, "after": str(new.dtype)})
    after = out.memory_usage(deep=True).sum() / 1024
    info = _info("optimize_types", {"types": {c["column"]: c["after"] for c in changes}},
                 f"{before:.1f} Ko devenus {after:.1f} Ko")
    info["details"] = {"memory_before_kb": round(before, 1), "memory_after_kb": round(after, 1),
                       "changes": changes}
    return out, info


MAX_CATEGORIES = 50
_DATE = re.compile(r"^\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})"
                   r"([ T]\d{1,2}:\d{2}(:\d{2})?)?\s*$")
KIND_ORDER = ("int", "float", "str", "category", "bool", "datetime")


def current_kind(s):
    """Type actuel d'une colonne, dans le vocabulaire de la carte « Convertir les types »."""
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_integer_dtype(s):
        return "int"
    if pd.api.types.is_float_dtype(s):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if isinstance(s.dtype, pd.CategoricalDtype):
        return "category"
    return "str"


def allowed_conversions(s):
    """Types vers lesquels la colonne peut vraiment être convertie, d'après ses valeurs.

    Chaque type est essayé sur les valeurs elles-mêmes : on ne propose que ceux qui
    réussissent et qui ont un sens (pas de date pour un poids, pas de booléen pour un âge).
    Le type actuel n'est pas proposé.
    """
    now = current_kind(s)
    values = s.dropna()
    numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    allowed = []
    for kind in KIND_ORDER:
        if kind == now:
            continue
        if kind == "str":
            ok = True
        elif kind == "category":
            ok = values.nunique() <= MAX_CATEGORIES
        elif kind == "datetime":
            ok = (not numeric and len(values) > 0
                  and values.astype(str).str.match(_DATE).all())
        else:
            try:
                _convert_series(s, kind)
                ok = len(values) > 0
            except (ValueError, TypeError):
                ok = False
        if ok:
            allowed.append(kind)
    if "datetime" in allowed:
        try:
            pd.to_datetime(values.astype(str), errors="raise", format="mixed", dayfirst=True)
        except (ValueError, TypeError):
            allowed.remove("datetime")
    return allowed
