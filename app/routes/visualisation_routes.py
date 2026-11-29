
from flask import Blueprint, render_template

from app.session_store import has_data

bp = Blueprint("visualisation", __name__, url_prefix="/visualisation")


@bp.route("/")
def index():
    return render_template("visualisation.html", active="visualisation", has_data=has_data())


# TODO : ajouter ici les routes d'actions (POST / JSON) de cette page.
