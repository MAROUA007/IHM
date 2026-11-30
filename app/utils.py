import base64
import io
import math
from functools import wraps

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flask import jsonify

from app.session_store import get_state


def to_json(obj):
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_json(v) for v in obj.tolist()]
    if isinstance(obj, pd.Series):
        return [to_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(obj) or math.isinf(obj) else float(obj)
    if obj is None or obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def ok(**data):
    return jsonify(to_json(data))


def error(message, status=400):
    return jsonify({"error": message}), status


def not_ready(what):
    return error(f"{what} : pas encore disponible côté serveur.", 501)


def column_types(df):
    numeric = df.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in df.columns if c not in numeric]
    return numeric, categorical


def df_info(df, **extra):
    numeric, categorical = column_types(df)
    return {
        "shape": list(df.shape),
        "columns": df.columns.tolist(),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        **extra,
    }


def require_data(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if get_state()["df"] is None:
            return error("Aucun dataset chargé. Importez d'abord un fichier.")
        return view(*args, **kwargs)
    return wrapper


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
