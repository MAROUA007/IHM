
"""Onglet « Prétraiter » : page + API de NETTOYAGE GLOBAL (`core/preprocessing/cleaning.py`).

Le nettoyage se fait AVANT la séparation train / test : toutes les actions
sont refusées (409) dès que `state["X_train"]` existe.

Les routes de transformation (valeurs manquantes, outliers, encodage,
normalisation) appartiennent à `transform.py` et ne sont pas ici.

Chaque action modifie `state["df"]` (jamais `df_raw`) et ajoute son `info`
à `state["history"]`.
"""

from flask import Blueprint, jsonify, render_template, request

from app.core import exploration as ex
from app.core.preprocessing import cleaning as cl
from app.session_store import get_state, has_data

bp = Blueprint("preprocessing", __name__, url_prefix="/preprocessing")

#page
@bp.route("/")
def index():
    return render_template("preprocessing.html", active="preprocessing", has_data=has_data())


# TODO : ajouter ici les routes d'actions (POST / JSON) de cette page.
class ApiError(ValueError):
    """Erreur de requête : message affiché tel quel à l'utilisateur."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@bp.errorhandler(ValueError)
def _handle_error(exc):
    return jsonify(error=str(exc)), getattr(exc, "status", 400)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _state_with_data(allow_after_split=False):
    state = get_state()
    if state["df"] is None:
        raise ApiError("Aucun dataset chargé. Importez un fichier d'abord.")
    if not allow_after_split and state["X_train"] is not None:
        raise ApiError("Le dataset est déjà séparé en train / test : "
                       "le nettoyage global doit être fait avant la séparation.", 409)
    return state


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def _log(state, steps):
    """Historique : `history.add_step(state, info)` quand il sera disponible."""
    for info in steps:
        state["history"].append(info)


def _apply(state, df_new, steps):
    """Enregistre le nouveau df et renvoie la réponse standard."""
    steps = steps if isinstance(steps, list) else [steps]
    state["df"] = df_new
    _log(state, steps)
    return jsonify(ok=True,
                   steps=steps,
                   shape=ex.get_shape(df_new),
                   duplicates=cl.count_duplicates(df_new),
                   types=ex.get_types(df_new),
                   head=ex.get_head(df_new))

# ---------------------------------------------------------------------------
# API : nettoyage global
# ---------------------------------------------------------------------------
@bp.route("/cleaning/suggestions")
def cleaning_suggestions():
    """Ce que le nettoyage propose, sans rien modifier."""
    state = _state_with_data(allow_after_split=True)
    df = state["df"]
    return jsonify(duplicates=cl.count_duplicates(df),
                   category_mapping=cl.suggest_category_mapping(df),
                   useless_columns=cl.suggest_useless_columns(df, target=state["target"]),
                   types=ex.get_types(df),
                   shape=ex.get_shape(df),
                   history=state["history"],
                   locked=state["X_train"] is not None)


@bp.route("/cleaning/duplicates", methods=["POST"])
def cleaning_duplicates():
    """Corps JSON optionnel : {"subset": ["col1", ...], "keep": "first"|"last"}."""
    state = _state_with_data()
    body = _body()
    subset = body.get("subset") or None
    keep = body.get("keep", "first")
    if keep not in ("first", "last"):
        raise ApiError("Paramètre 'keep' invalide (first ou last).")
    if subset:
        unknown = [c for c in subset if c not in state["df"].columns]
        if unknown:
            raise ApiError(f"Colonnes introuvables : {unknown}")
    df_new, info = cl.remove_duplicates(state["df"], subset=subset, keep=keep)
    return _apply(state, df_new, info)


@bp.route("/cleaning/categories", methods=["POST"])
def cleaning_categories():
    """Corps JSON optionnel : {"mapping": {"colonne": {"ancien": "nouveau"}}}.

    Sans `mapping`, applique les suggestions automatiques.
    """
    state = _state_with_data()
    mapping = _body().get("mapping")
    if mapping is not None:
        if not isinstance(mapping, dict) or not all(isinstance(m, dict) for m in mapping.values()):
            raise ApiError("'mapping' doit être de la forme {colonne: {ancien: nouveau}}.")
        unknown = [c for c in mapping if c not in state["df"].columns]
        if unknown:
            raise ApiError(f"Colonnes introuvables : {unknown}")
    df_new, info = cl.harmonize_categories(state["df"], mapping)
    return _apply(state, df_new, info)


@bp.route("/cleaning/types", methods=["POST"])
def cleaning_types():
    """Corps JSON : {"types": {"smokes": "bool", "age": "float"}}."""
    state = _state_with_data()
    types = _body().get("types")
    if not isinstance(types, dict) or not types:
        raise ApiError("Corps attendu : {\"types\": {colonne: type}}.")
    df_new, info = cl.convert_types(state["df"], types)
    return _apply(state, df_new, info)


@bp.route("/cleaning/drop-columns", methods=["POST"])
def cleaning_drop_columns():
    """Corps JSON : {"columns": ["col1", "col2"]} (la cible est protégée)."""
    state = _state_with_data()
    columns = _body().get("columns")
    if not isinstance(columns, list) or not columns:
        raise ApiError("Corps attendu : {\"columns\": [colonnes à supprimer]}.")
    df_new, info = cl.drop_columns(state["df"], columns, target=state["target"])
    return _apply(state, df_new, info)


@bp.route("/cleaning/auto", methods=["POST"])
def cleaning_auto():
    """Nettoyage automatique. Corps JSON optionnel :
    {"drop_dupes": true, "fix_categories": true, "drop_useless": true}."""
    state = _state_with_data()
    body = _body()
    df_new, steps = cl.clean_dataset(
        state["df"], target=state["target"],
        drop_dupes=bool(body.get("drop_dupes", True)),
        fix_categories=bool(body.get("fix_categories", True)),
        drop_useless=bool(body.get("drop_useless", True)))
    return _apply(state, df_new, steps)


@bp.route("/cleaning/reset", methods=["POST"])
def cleaning_reset():
    """Revient au dataset importé (`df_raw`) et efface l'historique de nettoyage."""
    state = _state_with_data()
    if state["df_raw"] is None:
        raise ApiError("Dataset d'origine introuvable : réimportez le fichier.")
    state["history"].clear()
    return _apply(state, state["df_raw"].copy(), [])
