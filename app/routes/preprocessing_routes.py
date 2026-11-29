
from flask import Blueprint, render_template

from app.session_store import has_data

bp = Blueprint("preprocessing", __name__, url_prefix="/preprocessing")


@bp.route("/")
def index():
    return render_template("preprocessing.html", active="preprocessing", has_data=has_data())


# TODO : ajouter ici les routes d'actions (POST / JSON) de cette page.
