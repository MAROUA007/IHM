"""Onglet « Explorer » : page + API JSON appelant `app/core/exploration.py`.

Toutes les routes `/visualisation/api/...` travaillent sur le dataset courant
(`state["df"]`) et renvoient du JSON. Les figures sont des dicts Plotly :
côté JS, `Plotly.newPlot(div, fig.data, fig.layout)`.
En cas d'erreur : `{"error": "message en français"}` avec un code 4xx.
"""
from flask import Blueprint, jsonify, render_template, request

from app.core import exploration as ex
from app.session_store import get_state, has_data
from app.utils import df_info, error, ok

bp = Blueprint("visualisation", __name__, url_prefix="/visualisation")


@bp.route("/overview")
def overview():
    df = get_state()["df"]
    if df is None:
        return error("Aucun dataset chargé. Importez d'abord un fichier.")
    return ok(**df_info(df), **ex.overview(df))


@bp.route("/distribution")
def distribution():
    """Histogramme (numérique) ou effectifs (catégoriel), tracés par Chart.js."""
    try:
        bins = request.args.get("bins", type=int)
        return ok(**ex.distribution(_df(), request.args.get("column"), bins))
    except ValueError as e:
        return error(str(e))


@bp.route("/box")
def box():
    try:
        return ok(**ex.box_data(_df(), request.args.get("column")))
    except ValueError as e:
        return error(str(e))


@bp.route("/correlation")
def correlation():
    try:
        return ok(**ex.correlation(_df(), request.args.get("method", "pearson")))
    except ValueError as e:
        return error(str(e))


class ApiError(ValueError):
    """Erreur de requête : message affiché tel quel à l'utilisateur."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@bp.errorhandler(ValueError)
def _handle_error(exc):
    return jsonify(error=str(exc)), getattr(exc, "status", 400)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _df():
    df = get_state()["df"]
    if df is None:
        raise ApiError("Aucun dataset chargé. Importez un fichier d'abord.")
    return df


def _column(df, name, numeric=False):
    if not name or name not in df.columns:
        raise ApiError(f"Colonne introuvable : {name!r}")
    if numeric and name not in ex.numeric_columns(df):
        raise ApiError(f"La colonne '{name}' n'est pas numérique.")
    return name


def _optional_column(df, name):
    return _column(df, name) if name else None


def _int_arg(name, default, low, high):
    raw = request.args.get(name)
    if raw in (None, ""):
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ApiError(f"Paramètre '{name}' invalide : entier attendu.")
    if not low <= value <= high:
        raise ApiError(f"Paramètre '{name}' hors limites ({low} à {high}).")
    return value


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
@bp.route("/")
def index():
    return render_template("visualisation.html", active="visualisation", has_data=has_data(),
                           needs_data=True)


# ---------------------------------------------------------------------------
# API : informations et statistiques
# ---------------------------------------------------------------------------
@bp.route("/api/report")
def api_report():
    """Tout pour remplir la page : info, types, aperçu, stats, manquants, corrélations."""
    state = get_state()
    return jsonify(ex.full_report(_df(), target=state["target"]))


@bp.route("/api/info")
def api_info():
    df = _df()
    return jsonify(info=ex.get_info(df), types=ex.get_types(df))


@bp.route("/api/head")
def api_head():
    return jsonify(ex.get_head(_df(), n=_int_arg("n", 10, 1, 200)))


@bp.route("/api/numeric-stats")
def api_numeric_stats():
    return jsonify(ex.describe_numeric(_df()))


@bp.route("/api/categorical-stats")
def api_categorical_stats():
    return jsonify(ex.describe_categorical(_df()))


@bp.route("/api/five-numbers")
def api_five_numbers():
    return jsonify(ex.five_number_summary(_df()))


@bp.route("/api/missing")
def api_missing():
    df = _df()
    return jsonify(table=ex.missing_summary(df), figure=ex.missing_bar(df))


# ---------------------------------------------------------------------------
# API : graphiques
# ---------------------------------------------------------------------------
@bp.route("/api/histogram")
def api_histogram():
    df = _df()
    col = _column(df, request.args.get("column"), numeric=True)
    color = _optional_column(df, request.args.get("color"))
    return jsonify(ex.histogram(df, col, bins=_int_arg("bins", 30, 2, 200), color=color))


@bp.route("/api/histograms")
def api_histograms():
    df = _df()
    color = _optional_column(df, request.args.get("color"))
    return jsonify(ex.all_histograms(df, bins=_int_arg("bins", 30, 2, 200), color=color))


@bp.route("/api/boxplot")
def api_boxplot():
    df = _df()
    col = _column(df, request.args.get("column"), numeric=True)
    by = _optional_column(df, request.args.get("by"))
    return jsonify(ex.boxplot(df, col, by=by))


@bp.route("/api/boxplots")
def api_boxplots():
    df = _df()
    by = _optional_column(df, request.args.get("by"))
    return jsonify(ex.all_boxplots(df, by=by))


@bp.route("/api/bar")
def api_bar():
    df = _df()
    return jsonify(ex.bar_counts(df, _column(df, request.args.get("column"))))


@bp.route("/api/scatter")
def api_scatter():
    df = _df()
    x = _column(df, request.args.get("x"), numeric=True)
    y = _column(df, request.args.get("y"), numeric=True)
    color = _optional_column(df, request.args.get("color"))
    return jsonify(ex.scatter(df, x, y, color=color))


@bp.route("/api/correlation")
def api_correlation():
    """Corrélation de Pearson entre les colonnes numériques (comme df.corr() du TP)."""
    df = _df()
    if len(ex.numeric_columns(df)) < 2:
        raise ApiError("Il faut au moins 2 colonnes numériques pour une corrélation.")
    return jsonify(matrix=ex.correlation_matrix(df),
                   top=ex.top_correlations(df, k=_int_arg("k", 10, 1, 100)),
                   figure=ex.correlation_heatmap(df))