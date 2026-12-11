from flask import Blueprint, render_template, request

from app.core import evaluation
from app.routes.classification_routes import _training_data
from app.session_store import get_state, has_data
from app.utils import error, ok

bp = Blueprint("evaluation", __name__, url_prefix="/evaluation")


@bp.route("/")
def index():
    return render_template("evaluation.html", active="evaluation", has_data=has_data(),
                           needs_data=True)


@bp.route("/cross-validate", methods=["POST"])
def cross_validate():
    state = get_state()
    wanted = (request.get_json(silent=True) or {}).get("models") or list(state["models"])
    models = {name: state["models"][name] for name in wanted if name in state["models"]}
    if not models:
        return error("Entraînez au moins un modèle à l'étape Entraîner.")
    try:
        X_train, _X_test, y_train, _y_test = _training_data(state)
        results = {name: evaluation.cross_validate_model(m, X_train, y_train) for name, m in models.items()}
    except ValueError as e:
        return error(str(e))
    state.setdefault("cv", {}).update(results)
    return ok(results=results)
