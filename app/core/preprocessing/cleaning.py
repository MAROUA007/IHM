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

import pandas as pd
import numpy as np

# Valeurs interprétées comme booléennes (comparées après strip + minuscules).
_TRUE_TOKENS = {"1", "1.0", "yes", "y", "true", "t", "oui", "o", "vrai"}
_FALSE_TOKENS = {"0", "0.0", "no", "n", "false", "f", "non", "faux"}

_CONVERTIBLE = {"int", "float", "str", "category", "bool", "datetime"}
# Textes qui veulent dire « valeur absente » (comparés en minuscules).
_MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "?", "-", "--", "nd", "n.d."}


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
        as_text = out[col].map(lambda v: v if pd.isna(v) else str(v))
        new = as_text.map(lambda v: v if pd.isna(v) else col_map.get(v, _norm(v)))
        changed += int((new.fillna("§") != as_text.fillna("§")).sum())
        out[col] = new
    return out, _info("harmonize_categories", {"mapping": mapping},
                      f"{changed} valeur(s) harmonisée(s) dans {len(mapping)} colonne(s)")


# ---------------------------------------------------------------------------
# 3. Conversion de types
# ---------------------------------------------------------------------------
def _convert_series(s, kind):
    if kind == "int":
        return pd.to_numeric(s, errors="raise").astype("Int64") if s.isna().any() \
            else pd.to_numeric(s, errors="raise").astype("int64")
    if kind == "float":
        return pd.to_numeric(s, errors="raise").astype("float64")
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
# 5. Nombres écrits en texte ("8000", " 12 500 ", "3,5")
# ---------------------------------------------------------------------------
def _parse_number(value):
    """Convertit un texte en float, ou NaN si ce n'est pas un nombre.

    Gère les espaces (y compris insécables) et apostrophes de milliers,
    la virgule décimale ("3,5") et les formats mixtes ("1.234,5" / "1,234.5" :
    le dernier séparateur est la décimale). Un séparateur seul est lu comme
    décimale : "8.000" donne 8.0.
    """
    if pd.isna(value):
        return np.nan
    text = str(value).replace("\u00a0", " ").strip()
    if text.lower() in _MISSING_TOKENS:
        return np.nan
    text = re.sub(r"[\s']", "", text)
    if "," in text and "." in text:
        decimal = "," if text.rfind(",") > text.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        text = text.replace(thousands, "").replace(decimal, ".")
    elif "," in text:
        text = text.replace(",", ".")
    if re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", text):
        return float(text)
    return np.nan


def _is_missing_token(value):
    return pd.isna(value) or str(value).replace("\u00a0", " ").strip().lower() in _MISSING_TOKENS


def suggest_numeric_columns(df, threshold=0.9):
    """Colonnes texte qui contiennent en fait des nombres : {colonne: détails}.

    Une colonne est proposée si au moins `threshold` (90 %) de ses valeurs
    renseignées sont des nombres. Les autres valeurs ("abc") deviendraient NaN :
    elles sont comptées dans `unparsable` pour que l'utilisateur voie le risque.
    """
    out = {}
    for col in _text_columns(df):
        filled = df[col][~df[col].map(_is_missing_token)]
        if filled.empty:
            continue
        parsed = filled.map(_parse_number)
        ratio = float(parsed.notna().mean())
        if ratio >= threshold:
            bad = filled[parsed.isna()]
            out[col] = {"examples": filled.astype(str).head(3).tolist(),
                        "unparsable": int(len(bad)),
                        "bad_examples": bad.astype(str).unique()[:3].tolist()}
    return out


def convert_numeric_strings(df, columns=None, threshold=0.9):
    """Transforme en nombres les colonnes texte comme "8000".

    Sans `columns`, convertit toutes celles de `suggest_numeric_columns`.
    Résultat : int64 si tout est entier et sans trou, sinon float64.
    Les textes non numériques ("N/A", "abc") deviennent NaN.
    """
    out = df.copy()
    if columns is None:
        columns = list(suggest_numeric_columns(out, threshold))
    unknown = [c for c in columns if c not in out.columns]
    if unknown:
        raise ValueError(f"colonnes introuvables : {unknown}")

    lost = 0
    for col in columns:
        parsed = out[col].map(_parse_number).astype("float64")
        lost += int((parsed.isna() & ~out[col].map(_is_missing_token)).sum())
        filled = parsed.dropna()
        if len(filled) == len(parsed) and (filled % 1 == 0).all():
            parsed = parsed.astype("int64")
        out[col] = parsed
    summary = f"{len(columns)} colonne(s) texte convertie(s) en nombres"
    if lost:
        summary += f" ({lost} valeur(s) non numérique(s) remplacée(s) par NaN)"
    return out, _info("convert_numeric_strings", {"columns": list(columns)}, summary)

# ---------------------------------------------------------------------------
# Nettoyage automatique (bouton « Nettoyer »)
# ---------------------------------------------------------------------------
def clean_dataset(df, target=None, drop_dupes=True, fix_categories=True,
                  drop_useless=True, fix_numeric=True):
    """Enchaîne : nombres en texte -> catégories -> doublons -> colonnes inutiles.

    `target` peut être None : la cible est choisie APRÈS le nettoyage, et ce
    nettoyage ne dépend pas d'elle (quand elle est connue, elle est protégée).
    Les doublons viennent après la normalisation, pour repérer aussi ceux qui
    ne différaient que par des espaces ou des majuscules.

    Retourne (df_propre, steps) où `steps` est la liste des `info` de chaque
    étape réellement appliquée (prête pour l'historique).
    """
    steps = []
    out = df

    if fix_numeric:
        if suggest_numeric_columns(out):
            out, info = convert_numeric_strings(out)
            steps.append(info)

    if fix_categories:
        mapping = suggest_category_mapping(out)
        if mapping:
            out, info = harmonize_categories(out, mapping)
            steps.append(info)

    if drop_dupes and count_duplicates(out):
        out, info = remove_duplicates(out)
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
    
    if name == "convert_numeric_strings":
        cols = [c for c in params["columns"] if c in df.columns]
        return convert_numeric_strings(df, cols)[0]
    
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
