from flask import Blueprint, render_template, request

from app.core import exploration
from app.session_store import get_state, has_data
from app.utils import df_info, error, fig_to_base64, ok, require_data

bp = Blueprint("visualisation", __name__, url_prefix="/visualisation")


@bp.route("/")
def index():
    return render_template("visualisation.html", active="visualisation", has_data=has_data(),
                           needs_data=True)


@bp.route("/overview")
@require_data
def overview():
    df = get_state()["df"]
    return ok(**df_info(df), **exploration.overview(df))


PLOTS = {
    "hist": lambda df, col: exploration.plot_hist(df, col, request.args.get("bins", 10, type=int)),
    "catdist": exploration.plot_catdist,
    "box": exploration.plot_box,
}


@bp.route("/plot")
@require_data
def plot():
    kind, column = request.args.get("type"), request.args.get("column")
    if kind not in PLOTS:
        return error("Type de graphique inconnu.")
    try:
        fig = PLOTS[kind](get_state()["df"], column)
    except ValueError as e:
        return error(str(e))
    return ok(image=fig_to_base64(fig))


@bp.route("/correlation")
@require_data
def correlation():
    try:
        return ok(**exploration.correlation(get_state()["df"], request.args.get("method", "pearson")))
    except ValueError as e:
        return error(str(e))
