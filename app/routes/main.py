
from flask import Blueprint, render_template

from app.session_store import get_state

bp = Blueprint("main", __name__)


@bp.route("/")
def index():
    state = get_state()
    df = state["df"]
    info = None
    if df is not None:
        info = {"filename": state["filename"], "rows": df.shape[0], "cols": df.shape[1]}
    return render_template("index.html", active="main", info=info)
