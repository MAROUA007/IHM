from flask import Blueprint, render_template, request

from app.core import exploration
from app.core.preprocessing.history import add_step
from app.core.split import split_data
from app.session_store import get_state, has_data
from app.utils import df_info, error, not_ready, ok, require_data

bp = Blueprint("preprocessing", __name__, url_prefix="/preprocessing")


@bp.route("/")
def index():
    return render_template("preprocessing.html", active="preprocessing", has_data=has_data(),
                           needs_data=True)


@bp.route("/categories")
@require_data
def categories():
    try:
        return ok(**exploration.category_counts(get_state()["df"], request.args.get("column")))
    except ValueError as e:
        return error(str(e))


@bp.route("/<step>", methods=["POST"])
@require_data
def run_step(step):
    handler = STEPS.get(step)
    if handler is None:
        return not_ready(f"L'étape « {step} »")
    try:
        return handler(get_state(), request.get_json(silent=True) or {})
    except ValueError as e:
        return error(str(e))


def _split(state, p):
    if not state["target"]:
        raise ValueError("Définissez d'abord la colonne cible, à l'étape Importer.")
    X_train, X_test, y_train, y_test = split_data(
        state["df"], state["target"],
        train_ratio=float(p.get("train_ratio", 0.8)),
        random_state=int(p.get("random_state", 42)),
        stratify=bool(p.get("stratify", True)),
    )
    state.update(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
                 models={}, results={}, transformers={})
    state["history"] = [h for h in state["history"] if h.get("step") != "split" and not h.get("apply")]
    add_step(state, "split", p)
    n_train, n_test = len(X_train), len(X_test)
    return ok(**df_info(state["df"], n_train=n_train, n_test=n_test,
                        message=f"{n_train} lignes pour le train, {n_test} pour le test"))


def _reset(state, _p):
    df = state["df_raw"].copy()
    target = state["target"] if state["target"] in df.columns else None
    state.update(df=df, target=target, history=[], transformers={}, X_train=None, X_test=None,
                 y_train=None, y_test=None, models={}, results={})
    return ok(**df_info(df, message="Dataset réinitialisé"))


STEPS = {
    "split": _split,
    "reset": _reset,
}
