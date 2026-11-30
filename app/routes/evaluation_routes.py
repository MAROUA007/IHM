
from flask import Blueprint, render_template

from app.session_store import has_data

bp = Blueprint("evaluation", __name__, url_prefix="/evaluation")


@bp.route("/")
def index():
    return render_template("evaluation.html", active="evaluation", has_data=has_data(),
                           needs_data=True)


# TODO : ajouter ici les routes d'actions (POST / JSON) de cette page.
