from flask import Blueprint, render_template, request

from app.core.loader import get_extension, get_sheet_names, load_dataset
from app.session_store import get_state, has_data, reset_state
from app.utils import df_info, error, ok, require_data

bp = Blueprint("import_data", __name__, url_prefix="/import")

MAX_CLASSES = 50


@bp.route("/")
def index():
    return render_template("import.html", active="import_data", has_data=has_data())


@bp.route("/reset", methods=["POST"])
def reset():
    """Oublie tout le travail de la session (appelé quand la page est rechargée)."""
    reset_state()
    return ok(message="Session remise à zéro")


@bp.route("/sheets", methods=["POST"])
def sheets():
    """Feuilles d'un classeur Excel, pour laisser choisir laquelle importer."""
    f = request.files.get("file")
    if f is None or not f.filename:
        return error("Aucun fichier reçu.")
    if get_extension(f.filename) not in ("xlsx", "xls"):
        return ok(sheets=[])
    try:
        return ok(sheets=get_sheet_names(f.stream, f.filename))
    except ValueError as e:
        return error(str(e))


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
    sheet = request.form.get("sheet") if get_extension(f.filename) in ("xlsx", "xls") else None
    return ok(**df_info(df, filename=f.filename, sheet=sheet or None, message="Fichier importé"))


@bp.route("/target", methods=["POST"])
@require_data
def target():
    state = get_state()
    df = state["df"]
    t = (request.get_json(silent=True) or {}).get("target")
    if state["X_train"] is not None and t != state["target"]:
        return error("Le jeu est déjà coupé en train / test avec la cible "
                     f"« {state['target']} ». Cliquez sur « Tout annuler » (Prétraiter) pour en changer.")
    if t not in df.columns:
        return error("Colonne cible inconnue.")
    n = df[t].nunique(dropna=True)
    if n > MAX_CLASSES:
        return error(f"« {t} » a {n} valeurs distinctes : c'est une valeur continue, "
                     "pas une classe. Choisissez une autre cible.")
    if n < 2:
        return error(f"« {t} » n'a qu'une seule valeur : il n'y a rien à prédire.")

    if state["X_train"] is None:
        state.update(target=t, models={}, results={})
    classes = [str(c) for c in df[t].dropna().unique()]
    return ok(**df_info(df, target=t, classes=classes, message=f"Cible : {t}"))
