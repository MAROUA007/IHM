
from flask import Blueprint, render_template

from app.session_store import has_data

bp = Blueprint("classification", __name__, url_prefix="/classification")


@bp.route("/")
def index():
    return render_template("classification.html", active="classification", has_data=has_data())


# TODO : ajouter ici les routes d'actions (POST / JSON) de cette page.
