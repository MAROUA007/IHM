import io

import pandas as pd
from scipy.io import arff


class LoaderError(ValueError):
    pass


def load_file(stream, filename, sep="auto", decimal=".", encoding="utf-8",
              na_values="?, NA, N/A, null, -", header=True):
    ext = filename.rsplit(".", 1)[-1].lower()
    na = [v.strip() for v in str(na_values or "").split(",") if v.strip()]
    raw = stream.read()

    if ext == "csv":
        df = _read_csv(raw, sep, decimal, encoding, na, header)
    elif ext in ("xlsx", "xls"):
        df = _read_excel(raw, ext, na, header)
    elif ext == "arff":
        df = _read_arff(raw, encoding)
    else:
        raise LoaderError("Format non pris en charge. Choisissez un CSV, un Excel ou un ARFF.")

    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[1] < 2:
        raise LoaderError("Une seule colonne lue : vérifiez le séparateur des colonnes.")
    if df.shape[0] < 2:
        raise LoaderError("Le fichier contient moins de deux lignes de données.")
    return df


def _read_csv(raw, sep, decimal, encoding, na, header):
    text = raw.decode("latin-1" if encoding == "latin-1" else "utf-8-sig", errors="replace")
    return pd.read_csv(
        io.StringIO(text),
        sep=None if sep in (None, "", "auto") else ("\t" if sep == "\\t" else sep),
        engine="python",
        decimal=decimal or ".",
        na_values=na,
        header=0 if str(header).lower() != "false" else None,
        skipinitialspace=True,
    )


def _read_excel(raw, ext, na, header):
    try:
        sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, na_values=na,
                               header=0 if str(header).lower() != "false" else None)
    except ImportError:
        lib = "openpyxl" if ext == "xlsx" else "xlrd"
        raise LoaderError(f"Lecture Excel impossible : installez {lib} (pip install {lib}), "
                          "ou enregistrez la feuille en CSV.")
    if len(sheets) > 1:
        raise LoaderError(f"Le fichier contient {len(sheets)} feuilles : gardez-en une seule.")
    return next(iter(sheets.values()))


def _read_arff(raw, encoding):
    text = raw.decode("latin-1" if encoding == "latin-1" else "utf-8", errors="replace")
    try:
        data, _meta = arff.loadarff(io.StringIO(text))
    except Exception as e:
        raise LoaderError(f"Fichier ARFF illisible : {e}")
    df = pd.DataFrame(data)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
            df[c] = df[c].replace("?", pd.NA)
    return df
