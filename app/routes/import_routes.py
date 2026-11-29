
from flask import Blueprint, render_template

from app.session_store import has_data

bp = Blueprint("import_data", __name__, url_prefix="/import")


@bp.route("/")
def index():
    return render_template("import.html", active="import_data", has_data=has_data())


# TODO : ajouter ici les routes d'actions (POST / JSON) de cette page.
