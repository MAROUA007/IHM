from flask import Blueprint, render_template, request

from app.core import prediction
from app.session_store import get_state, has_data
from app.utils import error, ok, require_data

bp = Blueprint("prediction", __name__, url_prefix="/prediction")


@bp.route("/")
def index():
    return render_template("prediction.html", active="prediction", has_data=has_data(),
                           needs_data=True)


@bp.route("/schema")
@require_data
def schema():
    try:
        return ok(**prediction.schema(get_state()))
    except ValueError as e:
        return error(str(e))


@bp.route("/predict", methods=["POST"])
@require_data
def predict():
    body = request.get_json(silent=True) or {}
    try:
        return ok(**prediction.predict_one(get_state(), body.get("model"), body.get("values") or {}))
    except ValueError as e:
        return error(str(e))
