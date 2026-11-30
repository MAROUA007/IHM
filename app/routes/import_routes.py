from flask import Blueprint, render_template, request

from app.core.loader import load_dataset
from app.session_store import get_state, has_data, reset_state
from app.utils import df_info, error, ok, require_data

bp = Blueprint("import_data", __name__, url_prefix="/import")

MAX_CLASSES = 50


@bp.route("/")
def index():
    return render_template("import.html", active="import_data", has_data=has_data())


@bp.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    if f is None or not f.filename:
        return error("Aucun fichier reçu.")
    try:
        sep = request.form.get("sep", "auto")
        df = load_dataset(
            f.stream, f.filename,
            sheet=request.form.get("sheet"),
            sep=None if sep in ("", "auto") else ("\t" if sep == "\\t" else sep),
            na_values=request.form.get("na_values", "?, NA, N/A, null, -"),
            decimal=request.form.get("decimal", "."),
        )
    except ValueError as e:
        return error(str(e))
    except Exception as e:
        return error(f"Impossible de lire le fichier : {e}")

    reset_state()
    state = get_state()
    state.update(filename=f.filename, df_raw=df, df=df.copy())
    return ok(**df_info(df, filename=f.filename, message="Fichier importé"))


@bp.route("/target", methods=["POST"])
@require_data
def target():
    state = get_state()
    df = state["df"]
    t = (request.get_json(silent=True) or {}).get("target")
    if t not in df.columns:
        return error("Colonne cible inconnue.")
    n = df[t].nunique(dropna=True)
    if n > MAX_CLASSES:
        return error(f"« {t} » a {n} valeurs distinctes : c'est une valeur continue, "
                     "pas une classe. Choisissez une autre cible.")
    if n < 2:
        return error(f"« {t} » n'a qu'une seule valeur : il n'y a rien à prédire.")

    state.update(target=t, X_train=None, X_test=None, y_train=None, y_test=None,
                 models={}, results={})
    classes = [str(c) for c in df[t].dropna().unique()]
    return ok(**df_info(df, target=t, classes=classes, message=f"Cible : {t}"))
