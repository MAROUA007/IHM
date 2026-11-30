# Import CSV / Excel  / ARFF 
"""Lecture des fichiers de données : CSV, Excel (une feuille) et ARFF.

Logique pure : aucun import Flask. Toutes les fonctions acceptent soit un
chemin (str / Path), soit un objet fichier (ex. `request.files["file"]`
de Flask, qui expose `.read()`), et retournent un DataFrame pandas.
En cas de problème, elles lèvent `ValueError` avec un message en français
que la route peut afficher tel quel.

Usage dans une route :
    from app.core.loader import load_dataset
    f = request.files["file"]
    df = load_dataset(f, f.filename, sheet=request.form.get("sheet"))
"""
import csv
import io
import os

import pandas as pd

ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls", "arff"}   # même liste que config.py

# Encodages essayés dans l'ordre pour un CSV (utf-8-sig retire le BOM d'Excel).
_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
_SEPARATORS = [",", ";", "\t", "|"]


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def get_extension(filename):
    return os.path.splitext(str(filename))[1].lower().lstrip(".")


def allowed_file(filename):
    return get_extension(filename) in ALLOWED_EXTENSIONS


def _read_bytes(source):
    """Retourne le contenu binaire d'un chemin ou d'un objet fichier."""
    if hasattr(source, "read"):
        data = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        if isinstance(data, str):
            data = data.encode("utf-8")
    else:
        try:
            with open(source, "rb") as fh:
                data = fh.read()
        except OSError as exc:
            raise ValueError(f"Impossible d'ouvrir le fichier : {exc}") from exc
    if not data or not data.strip():
        raise ValueError("Le fichier est vide.")
    return data


def _decode(data):
    """Décode du texte en essayant plusieurs encodages courants."""
    for enc in _ENCODINGS:
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Encodage du fichier non reconnu (essayez de l'enregistrer en UTF-8).")


def _finalize(df, label):
    """Contrôles et nettoyage communs à tous les formats."""
    if df is None or df.shape[1] == 0 or df.shape[0] == 0:
        raise ValueError(f"Le fichier {label} ne contient aucune donnée exploitable.")
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    dupes = df.columns[df.columns.duplicated()].tolist()
    if dupes:
        raise ValueError(f"Noms de colonnes en double : {sorted(set(dupes))}")
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")  # lignes / colonnes vides
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def _detect_separator(text):
    sample = "\n".join(text.splitlines()[:50])
    try:
        return csv.Sniffer().sniff(sample, delimiters="".join(_SEPARATORS)).delimiter
    except csv.Error:
        # repli : le séparateur le plus fréquent sur la première ligne
        first = text.splitlines()[0] if text.splitlines() else ""
        return max(_SEPARATORS, key=first.count) if any(s in first for s in _SEPARATORS) else ","


def _na_list(na_values):
    if na_values is None:
        return None
    if isinstance(na_values, str):
        return [v.strip() for v in na_values.split(",") if v.strip()]
    return list(na_values)


def load_csv(source, sep=None, na_values=None, decimal="."):
    """Lit un CSV (encodage et séparateur détectés automatiquement si `sep` est None)."""
    text = _decode(_read_bytes(source))
    sep = sep or _detect_separator(text)
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, na_values=_na_list(na_values),
                         decimal=decimal or ".", skipinitialspace=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"CSV illisible : {exc}") from exc
    return _finalize(df, "CSV")


# ---------------------------------------------------------------------------
# Excel (une seule feuille)
# ---------------------------------------------------------------------------
def _excel_engine(filename):
    return "xlrd" if get_extension(filename) == "xls" else "openpyxl"


def get_sheet_names(source, filename="data.xlsx"):
    """Liste les feuilles d'un classeur (pour laisser l'utilisateur choisir)."""
    data = _read_bytes(source)
    try:
        with pd.ExcelFile(io.BytesIO(data), engine=_excel_engine(filename)) as xl:
            return list(xl.sheet_names)
    except ImportError as exc:
        lib = _excel_engine(filename)
        raise ValueError(f"Lecture Excel impossible : installez `{lib}` "
                         f"(pip install {lib}) ou enregistrez la feuille en CSV.") from exc
    except Exception as exc:
        raise ValueError(f"Fichier Excel illisible : {exc}") from exc


def load_excel(source, filename="data.xlsx", sheet=None, na_values=None):
    """Lit UNE feuille : `sheet` = nom ou index (0 par défaut = première feuille)."""
    data = _read_bytes(source)
    names = get_sheet_names(io.BytesIO(data), filename)
    if sheet in (None, ""):
        sheet = 0
    elif isinstance(sheet, str) and sheet not in names:
        if sheet.isdigit():
            sheet = int(sheet)
        else:
            raise ValueError(f"Feuille '{sheet}' introuvable. Feuilles disponibles : {names}")
    if isinstance(sheet, int) and not 0 <= sheet < len(names):
        raise ValueError(f"Index de feuille {sheet} invalide ({len(names)} feuille(s)).")
    df = pd.read_excel(io.BytesIO(data), sheet_name=sheet, engine=_excel_engine(filename),
                       na_values=_na_list(na_values))
    return _finalize(df, "Excel")


# ---------------------------------------------------------------------------
# ARFF
# ---------------------------------------------------------------------------
def load_arff(source):
    """Lit un fichier ARFF (Weka) ; les attributs nominaux deviennent des chaînes."""
    text = _decode(_read_bytes(source))
    try:
        import arff   # paquet `liac-arff`
    except ImportError:
        return _finalize(_load_arff_scipy(text), "ARFF")

    try:
        content = arff.load(io.StringIO(text))
    except Exception as exc:    # liac-arff lève plusieurs types d'erreurs
        raise ValueError(f"ARFF invalide : {exc}") from exc

    columns = [name for name, _ in content["attributes"]]
    df = pd.DataFrame(content["data"], columns=columns)
    for name, kind in content["attributes"]:
        if isinstance(kind, (list, tuple)):          # nominal -> texte
            df[name] = df[name].astype("object")
        elif str(kind).upper() in {"NUMERIC", "REAL", "INTEGER"}:
            df[name] = pd.to_numeric(df[name], errors="coerce")
    return _finalize(df, "ARFF")


def _load_arff_scipy(text):
    from scipy.io import arff as sarff
    try:
        data, _meta = sarff.loadarff(io.StringIO(text))
    except Exception as exc:
        raise ValueError(f"ARFF invalide : {exc}") from exc
    df = pd.DataFrame(data)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
            df[col] = df[col].replace("?", None)
    return df


# ---------------------------------------------------------------------------
# Point d'entrée unique
# ---------------------------------------------------------------------------
def load_dataset(source, filename, sheet=None, sep=None, na_values=None, decimal="."):
    """Choisit le bon lecteur selon l'extension de `filename`."""
    ext = get_extension(filename)
    if ext == "csv":
        return load_csv(source, sep=sep, na_values=na_values, decimal=decimal)
    if ext in ("xlsx", "xls"):
        return load_excel(source, filename, sheet=sheet, na_values=na_values)
    if ext == "arff":
        return load_arff(source)
    raise ValueError(f"Format '.{ext}' non supporté. Formats acceptés : "
                     f"{', '.join('.' + e for e in sorted(ALLOWED_EXTENSIONS))}")