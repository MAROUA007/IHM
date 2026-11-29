
from flask import Blueprint, render_template

from app.session_store import has_data

bp = Blueprint("prediction", __name__, url_prefix="/prediction")


@bp.route("/")
def index():
    return render_template("prediction.html", active="prediction", has_data=has_data())


# TODO : ajouter ici les routes d'actions (POST / JSON) de cette page.
