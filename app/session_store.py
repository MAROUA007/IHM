"""État serveur par utilisateur (remplace st.session_state).

Le cookie de session Flask ne contient qu'un identifiant ("sid").
Le DataFrame, les modèles, les scalers... restent en mémoire serveur.

Usage dans une route :
    from app.session_store import get_state
    state = get_state()
    state["df"] = df
"""
import copy
import uuid
from threading import Lock

from flask import session

# Clés partagées : ne pas en ajouter sans prévenir.
DEFAULTS = {
    "filename": None,      # nom du fichier importé
    "df_raw": None,        # dataset importé, jamais modifié
    "df": None,            # dataset courant (prétraité)
    "target": None,        # nom de la colonne cible
    "history": [],         # étapes de prétraitement : [{"step": "minmax", "params": {...}}]
    "transformers": {},    # scalers, encoders, imputers fittés (réutilisés à la prédiction)
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "models": {},          # {"KNN": model, "NB": model, "C4.5": model, "CART": model, "MLP": model}
    "results": {},         # {"KNN": {"accuracy": ..., "f1": ...}, ...}
    "eval_details": {},    # {"knn": {"params", "confusion_matrix", "best_depth"}} (pour l'assistant)
    "cv": {},              # résultats de la validation croisée par modèle
    "k_curve": None,       # dernier résultat de la courbe de k
    "tuning": {},          # recherche des meilleurs paramètres, par modèle
}

_STORE = {}
_LOCK = Lock()


def get_state():
    """Retourne le dictionnaire d'état de l'utilisateur courant (le crée si besoin)."""
    with _LOCK:
        sid = session.get("sid")
        if sid is None or sid not in _STORE:
            sid = uuid.uuid4().hex
            session["sid"] = sid
            _STORE[sid] = copy.deepcopy(DEFAULTS)
        return _STORE[sid]


def reset_state():
    """Remet l'état de l'utilisateur à zéro."""
    state = get_state()
    state.clear()
    state.update(copy.deepcopy(DEFAULTS))


def has_data():
    return get_state()["df"] is not None


def current_df(state=None):
    """Données affichées : après la séparation, train + test tels que prétraités."""
    state = state or get_state()
    if state.get("X_train") is None:
        return state["df"]
    import pandas as pd
    target = state["target"]
    parts = [x.assign(**{target: y.values}) for x, y in
             ((state["X_train"], state["y_train"]), (state["X_test"], state["y_test"]))]
    return pd.concat(parts, ignore_index=True)
