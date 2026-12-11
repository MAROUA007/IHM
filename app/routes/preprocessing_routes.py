import io
import os

import pandas as pd
from flask import Blueprint, jsonify, render_template, request, send_file

from app.core import exploration as ex
from app.core.preprocessing import cleaning as cl
from app.core.preprocessing import transform as tr
from app.core.preprocessing.history import add_step
from app.core.split import split_data
from app.session_store import get_state, has_data
from app.utils import df_info, error, not_ready, ok, require_data
from copy import deepcopy

bp = Blueprint("preprocessing", __name__, url_prefix="/preprocessing")

UNDO_LIMIT = 5
UNDO_FIELDS = (
    "df", "history", "transformers",
    "X_train", "X_test", "y_train", "y_test",
)


def _undo_stack(state):
    stack = state.setdefault("preprocessing_undo", [])

    # Un autre fichier ou une autre cible démarre un nouvel historique.
    if stack and (
        stack[-1]["raw"] is not state["df_raw"]
        or stack[-1]["target"] != state["target"]
        or stack[-1]["history_after"] != state["history"]
    ):
        stack.clear()

    return stack


def _snapshot(state):
    return deepcopy({key: state[key] for key in UNDO_FIELDS})


def _remember_step(stack, state, before):
    stack.append({
        "before": before,
        "raw": state["df_raw"],
        "target": state["target"],
        "history_after": deepcopy(state["history"]),
    })
    del stack[:-UNDO_LIMIT]

@bp.route("/")
def index():
    loaded = has_data()
    return render_template(
        "preprocessing.html",
        active="preprocessing",
        has_data=loaded,
        needs_data=True,
        can_undo=loaded and bool(_undo_stack(get_state())),
    )


@bp.route("/categories")
@require_data
def categories():
    try:
        return ok(**ex.category_counts(get_state()["df"], request.args.get("column")))
    except ValueError as e:
        return error(str(e))


@bp.route("/numeric-text")
@require_data
def numeric_text():
    """Colonnes texte qui sont en fait des nombres ('8888', (8888), "1 234,5")."""
    state = get_state()
    return ok(columns=cl.suggest_numeric_text(state["df"], target=state["target"]))


@bp.route("/outliers/preview")
@require_data
def outliers_preview():
    """Outliers de chaque attribut selon la règle du boxplot, bornes apprises sur le train."""
    state = get_state()
    columns = [c for c in (request.args.get("columns") or "").split(",") if c]
    try:
        factor = float(request.args.get("factor", tr.DEFAULT_IQR_FACTOR))
        if state["X_train"] is None:
            df = state["df"].drop(columns=[state["target"]]) if state["target"] else state["df"]
            return ok(**tr.detect_outliers(df, None, columns, factor), split=False)
        return ok(**tr.detect_outliers(state["X_train"], state["X_test"], columns, factor), split=True)
    except ValueError as e:
        return error(str(e))


@bp.route("/download")
@require_data
def download():
    state = get_state()
    if state["X_train"] is None:
        data = state["df"]
    else:
        target = state["target"]
        parts = [X.assign(**{target: y, "ensemble": name})
                 for X, y, name in ((state["X_train"], state["y_train"], "train"),
                                    (state["X_test"], state["y_test"], "test"))]
        data = pd.concat(parts)
    name = os.path.splitext(state["filename"] or "dataset")[0] + "_pretraite.csv"
    buf = io.BytesIO(data.to_csv(index=False).encode("utf-8-sig"))
    return send_file(buf, mimetype="text/csv", as_attachment=True, download_name=name)


@bp.route("/<step>", methods=["POST"])
@require_data
def run_step(step):
    handler = STEPS.get(step)
    if handler is None:
        return not_ready(f"L'étape « {step} »")

    state = get_state()
    params = request.get_json(silent=True) or {}

    try:
        if step == "analyze":
            return handler(state, params)

        if step == "reset":
            response = handler(state, params)
            state.pop("preprocessing_undo", None)
            return response

        stack = _undo_stack(state)
        before = _snapshot(state)
        response = handler(state, params)
        _remember_step(stack, state, before)
        return response
    except ValueError as e:
        return error(str(e))


@bp.route("/undo", methods=["POST"])
@require_data
def undo():
    state = get_state()
    stack = _undo_stack(state)
    if not stack:
        return error("Aucune étape à annuler.")

    before = stack[-1]["before"]
    split = before["X_train"] is not None

    response = ok(**df_info(
        before["df"],
        message="Dernière étape annulée.",
        can_undo=len(stack) > 1,
        history_steps=[entry["step"] for entry in before["history"]],
        split=split,
        n_train=len(before["X_train"]) if split else None,
        n_test=len(before["X_test"]) if split else None,
    ))

    state.update(before, models={}, results={}, eval_details={}, cv={}, k_curve=None, tuning={})
    stack.pop()
    return response


def _before_split(state):
    if state["X_train"] is not None:
        raise ValueError("Le nettoyage se fait avant la coupe train / test. "
                         "Cliquez sur « Tout annuler » pour le refaire.")


def _save(state, df, info, **extra):
    state["df"] = df
    add_step(state, info["step"], info["params"], summary=info["summary"])
    return ok(**df_info(
        df,
        message=info["summary"],
        history_step=info["step"],
        **extra,
    ))


def _numeric_text(state, p):
    _before_split(state)
    columns = p.get("columns") or []
    if not columns:
        raise ValueError("Aucun attribut sélectionné.")
    if state["target"] in columns:
        raise ValueError("La cible ne se convertit pas ici.")
    df, info = cl.convert_numeric_text(state["df"], columns)
    return _save(state, df, info)


def _types(state, _p):
    _before_split(state)
    df, info = cl.optimize_types(state["df"], target=state["target"])
    return _save(state, df, info, details=info["details"])

@bp.get("/column-types")
@require_data
def column_types():
    state = get_state()
    df = state["df"]

    columns = [
        {"name": str(column), "dtype": str(dtype), "allowed": cl.allowed_conversions(df[column])}
        for column, dtype in df.dtypes.items()
        if column != state["target"]
    ]

    return ok(columns=columns, locked=state["X_train"] is not None)


def _convert_selected_types(state, p):
    _before_split(state)

    choices = p.get("types")
    if not isinstance(choices, dict) or not choices:
        raise ValueError("Choisissez au moins une colonne et son nouveau type.")

    # Les noms reçus en JSON sont du texte, même pour un en-tête numérique.
    columns_by_name = {str(column): column for column in state["df"].columns}
    types = {}

    for name, kind in choices.items():
        if name not in columns_by_name:
            raise ValueError(f"Colonne introuvable : {name}")

        column = columns_by_name[name]
        if column == state["target"]:
            raise ValueError("La colonne cible est protégée.")
        if not isinstance(kind, str):
            raise ValueError(f"Type invalide pour la colonne « {name} ».")
        if kind not in cl.allowed_conversions(state["df"][column]):
            raise ValueError(f"« {name} » ne peut pas être converti en {kind} d'après ses valeurs.")

        types[column] = kind

    df, info = cl.convert_types(state["df"], types)
    return _save(state, df, info)


def _analyze(state, p):
    df, target = state["df"], state["target"]
    n = len(df)
    empty_th = float(p.get("empty_threshold", 50))
    const_th = float(p.get("constant_threshold", 95))
    corr_th = float(p.get("corr_threshold", 0.9))

    found = {}
    for col, reason in cl.suggest_useless_columns(df, target=target,
                                                  missing_threshold=empty_th / 100).items():
        miss = df[col].isna().mean() * 100
        found[col] = {"column": col, "reason": reason,
                      "detail": f"{miss:.1f} % manquants, {df[col].nunique()} valeur(s) distincte(s)"}

    for col in df.columns:
        if col == target or col in found or not n:
            continue
        top = df[col].value_counts(dropna=True)
        if len(top) and top.iloc[0] / n * 100 > const_th:
            found[col] = {"column": col, "reason": "Quasi constant",
                          "detail": f"« {top.index[0]} » = {top.iloc[0] / n * 100:.1f} %"}

    for pair in ex.top_correlations(df.drop(columns=[target]) if target else df, k=100):
        if abs(pair["corr"]) > corr_th and pair["var2"] not in found:
            found[pair["var2"]] = {"column": pair["var2"], "reason": "Forte corrélation",
                                   "detail": f"r = {pair['corr']:.2f} avec {pair['var1']}"}

    s = list(found.values())
    return ok(suggestions=s, message=f"{len(s)} attribut(s) suspect(s)")


def _drop_attributes(state, p):
    _before_split(state)
    columns = p.get("columns") or []
    if not columns:
        raise ValueError("Aucun attribut sélectionné.")
    df, info = cl.drop_columns(state["df"], columns, target=state["target"])
    return _save(state, df, info)


def _duplicates(state, p):
    _before_split(state)
    keep = p.get("keep", "first")
    if keep not in ("first", "last"):
        raise ValueError("Paramètre « keep » invalide.")
    df, info = cl.remove_duplicates(state["df"], keep=keep)
    return _save(state, df, info)


def _standardize(state, p):
    _before_split(state)
    column, mapping = p.get("column"), p.get("mapping") or {}
    if column not in state["df"].columns:
        raise ValueError("Attribut inconnu.")
    if not mapping:
        raise ValueError("Aucune correction saisie.")
    df, info = cl.harmonize_categories(state["df"], {column: mapping})
    return _save(state, df, info)


def _split(state, p):
    if not state["target"]:
        raise ValueError("Choisissez d'abord la colonne à prédire.")
    no_target = int(state["df"][state["target"]].isna().sum())
    X_train, X_test, y_train, y_test = split_data(
        state["df"], state["target"],
        train_ratio=float(p.get("train_ratio", 0.8)),
        random_state=int(p.get("random_state", 42)),
        stratify=bool(p.get("stratify", True)),
    )
    state.update(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
                 models={}, results={}, transformers={}, eval_details={}, cv={}, k_curve=None, tuning={})
    state["history"] = [h for h in state["history"] if h.get("step") != "split" and not h.get("apply")]
    n_train, n_test = len(X_train), len(X_test)
    message = f"{n_train} lignes pour le train, {n_test} pour le test"
    if no_target:
        message += f" ({no_target} ligne(s) sans cible écartée(s))"
    add_step(state, "split", p, summary=message)
    return ok(**df_info(state["df"], n_train=n_train, n_test=n_test, message=message,
                        post=_post_info(state)))


# ---------------------------------------------------------------------------
# Après la coupe : fit sur le train, appliqué au train et au test (transform.py)
# ---------------------------------------------------------------------------
def _numeric(X):
    return list(X.select_dtypes(include="number").columns)


def _categorical(X):
    numeric = set(_numeric(X))
    return [c for c in X.columns
            if c not in numeric and not pd.api.types.is_bool_dtype(X[c])]


def _post_info(state):
    """Colonnes du train telles qu'elles sont maintenant (après encodage, etc.)."""
    X_train, X_test = state["X_train"], state["X_test"]
    encoded = set(state["transformers"].get("encoded", []))
    miss_tr, miss_te = X_train.isna().sum(), X_test.isna().sum()
    return {
        "numeric": [c for c in _numeric(X_train) if c not in encoded],
        "categorical": _categorical(X_train),
        "missing_train": int(miss_tr.sum()), "missing_test": int(miss_te.sum()),
        "missing_columns": [c for c in X_train.columns if miss_tr[c] or miss_te[c]],
    }

def _count_changed(before, after):
    """Cellules numériques modifiées entre deux versions (mêmes lignes, mêmes colonnes)."""
    rows = before.index.intersection(after.index)
    cols = [c for c in before.columns if c in after.columns
            and pd.api.types.is_numeric_dtype(before[c]) and pd.api.types.is_numeric_dtype(after[c])]
    if not len(rows) or not cols:
        return 0
    b, a = before.loc[rows, cols].astype(float), after.loc[rows, cols].astype(float)
    return int(((b - a).abs() > 1e-12).sum().sum())

    # Colonnes issues de l'encodage : exclues de la liste « numériques » de l'interface.
    rules = steps.get("encoding", {}).get("encodings", {})
    created = [c for c in train.columns if c not in base[0].columns]
    labels = [c for c, m in rules.items() if m == "label" and c in train.columns]

def _step_summary(base, steps, name):
    """Ce qu'a changé l'étape `name` : on compare les données juste avant et juste après elle."""
    order = list(tr.TRANSFORMS)
    before_steps = {k: v for k, v in steps.items() if order.index(k) < order.index(name)}
    (b_tr, b_te, _, _), _ = tr.prepare(base, before_steps)
    (a_tr, a_te, _, _), _ = tr.prepare(base, {**before_steps, name: steps[name]})
    p = steps[name]
    dropped = len(b_tr) - len(a_tr)
    if name == "missing":
        n_tr = int(b_tr.isna().sum().sum() - a_tr.isna().sum().sum())
        n_te = int(b_te.isna().sum().sum() - a_te.isna().sum().sum())
        if dropped:
            return f"{dropped} ligne(s) du train supprimée(s), {n_te} valeur(s) du test complétée(s)"
        return f"{n_tr} valeur(s) complétée(s) dans le train, {n_te} dans le test"
    if name == "outliers":
        if p.get("method") == "none":
            return "Outliers conservés"
        n_te = _count_changed(b_te, a_te)
        if dropped:
            return (f"{dropped} ligne(s) du train supprimée(s) ({dropped / len(b_tr) * 100:.1f} %), "
                    f"{n_te} valeur(s) du test ramenée(s) aux bornes")
        return f"{_count_changed(b_tr, a_tr)} valeur(s) du train et {n_te} du test ramenée(s) aux bornes"
    if name == "encoding":
        created = [c for c in a_tr.columns if c not in b_tr.columns]
        labels = [c for c, m in (p.get("encodings") or {}).items() if m == "label"]
        parts = []
        if created:
            parts.append(f"One-Hot : {len(created)} colonne(s) créée(s)")
        if labels:
            parts.append(f"Label : {len(labels)} attribut(s) numéroté(s)")
        return " ; ".join(parts) or "Aucun attribut encodé"
    if name == "normalization":
        cols = [c for c in b_tr.columns if c in a_tr.columns and _count_changed(b_tr[[c]], a_tr[[c]])]
        method = "Min-Max" if p.get("method") == "minmax" else "Z-score"
        return f"{method} sur {len(cols)} attribut(s), appris sur le train"
    return "Étape appliquée"

    state.update(X_train=train, X_test=test, y_train=y_train, y_test=y_test,
                 models={}, results={}, transformers={"encoded": created + labels},
                 history=history)

def _transform(state, name, params):
    base = tr.original_split(state)
    steps = tr.recipe(state)
    steps[name] = params

    # Repartir du split initial permet de changer une option après un premier clic.
    (train, test, y_train, y_test), fitted = tr.prepare(base, steps)

    # Colonnes issues de l'encodage : exclues de la liste « numériques » de l'interface.
    rules = steps.get("encoding", {}).get("encodings", {})
    created = [c for c in train.columns if c not in base[0].columns]
    labels = [c for c, m in rules.items() if m == "label" and c in train.columns]

    summaries = {e["step"]: e.get("summary") for e in state["history"] if e["step"] in tr.TRANSFORMS}
    summaries[name] = _step_summary(base, steps, name)
    history = [e for e in state["history"] if e["step"] not in tr.TRANSFORMS]

    state.update(X_train=train, X_test=test, y_train=y_train, y_test=y_test,
                 models={}, results={}, transformers={"encoded": created + labels},
                 history=history, eval_details={}, cv={}, k_curve=None, tuning={})

    for step_name, apply in fitted.items():
        add_step(state, step_name, steps[step_name],
                 apply=tr.for_prediction(step_name, apply), fitted=apply,
                 summary=summaries.get(step_name))

    return ok(**df_info(
        state["df"], n_train=len(train), n_test=len(test), models_invalidated=True,
        message=f"{summaries[name]}. Train : {len(train)} lignes, test : {len(test)} lignes.",
        post=_post_info(state),
    ))


def _reset(state, _p):
    df = state["df_raw"].copy()
    target = state["target"] if state["target"] in df.columns else None
    state.update(df=df, target=target, history=[], transformers={}, X_train=None, X_test=None,
                 y_train=None, y_test=None, models={}, results={}, eval_details={}, cv={}, k_curve=None, tuning={})
    return ok(**df_info(df, message="Dataset réinitialisé"))


STEPS = {
    "numeric_text": _numeric_text,
    "types": _types,
    "convert_types": _convert_selected_types,
    "analyze": _analyze,
    "drop_attributes": _drop_attributes,
    "duplicates": _duplicates,
    "standardize": _standardize,
    "split": _split,
    "missing": lambda state, p: _transform(state, "missing", p),
    "outliers": lambda state, p: _transform(state, "outliers", p),
    "encoding": lambda state, p: _transform(state, "encoding", p),
    "normalization": lambda state, p: _transform(state, "normalization", p),
    "reset": _reset,
}


class ApiError(ValueError):
    """Erreur de requête : message affiché tel quel à l'utilisateur."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@bp.errorhandler(ValueError)
def _handle_error(exc):
    return jsonify(error=str(exc)), getattr(exc, "status", 400)


def _state_with_data(allow_after_split=False):
    state = get_state()
    if state["df"] is None:
        raise ApiError("Aucun dataset chargé. Importez un fichier d'abord.")
    if not allow_after_split and state["X_train"] is not None:
        raise ApiError("Le dataset est déjà séparé en train / test : "
                       "le nettoyage global doit être fait avant la séparation.", 409)
    return state


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def _log(state, steps):
    for info in steps:
        add_step(state, info["step"], info["params"])


def _apply(state, df_new, steps):
    """Enregistre le nouveau df et renvoie la réponse standard."""
    steps = steps if isinstance(steps, list) else [steps]
    stack = _undo_stack(state) if steps else None
    before = _snapshot(state) if steps else None
    state["df"] = df_new
    _log(state, steps)
    if steps:
        _remember_step(stack, state, before)
    return jsonify(ok=True,
                   steps=steps,
                   shape=ex.get_shape(df_new),
                   duplicates=cl.count_duplicates(df_new),
                   types=ex.get_types(df_new),
                   head=ex.get_head(df_new))


@bp.route("/cleaning/suggestions")
def cleaning_suggestions():
    """Ce que le nettoyage propose, sans rien modifier."""
    state = _state_with_data(allow_after_split=True)
    df = state["df"]
    return jsonify(duplicates=cl.count_duplicates(df),
                   category_mapping=cl.suggest_category_mapping(df),
                   useless_columns=cl.suggest_useless_columns(df, target=state["target"]),
                   types=ex.get_types(df),
                   shape=ex.get_shape(df),
                   history=[{"step": h["step"], "params": h["params"]} for h in state["history"]],
                   locked=state["X_train"] is not None)


@bp.route("/cleaning/duplicates", methods=["POST"])
def cleaning_duplicates():
    """Corps JSON optionnel : {"subset": ["col1", ...], "keep": "first"|"last"}."""
    state = _state_with_data()
    body = _body()
    subset = body.get("subset") or None
    keep = body.get("keep", "first")
    if keep not in ("first", "last"):
        raise ApiError("Paramètre 'keep' invalide (first ou last).")
    if subset:
        unknown = [c for c in subset if c not in state["df"].columns]
        if unknown:
            raise ApiError(f"Colonnes introuvables : {unknown}")
    df_new, info = cl.remove_duplicates(state["df"], subset=subset, keep=keep)
    return _apply(state, df_new, info)


@bp.route("/cleaning/categories", methods=["POST"])
def cleaning_categories():
    """Corps JSON optionnel : {"mapping": {"colonne": {"ancien": "nouveau"}}}.

    Sans `mapping`, applique les suggestions automatiques.
    """
    state = _state_with_data()
    mapping = _body().get("mapping")
    if mapping is not None:
        if not isinstance(mapping, dict) or not all(isinstance(m, dict) for m in mapping.values()):
            raise ApiError("'mapping' doit être de la forme {colonne: {ancien: nouveau}}.")
        unknown = [c for c in mapping if c not in state["df"].columns]
        if unknown:
            raise ApiError(f"Colonnes introuvables : {unknown}")
    df_new, info = cl.harmonize_categories(state["df"], mapping)
    return _apply(state, df_new, info)


@bp.route("/cleaning/types", methods=["POST"])
def cleaning_types():
    """Corps JSON : {"types": {"smokes": "bool", "age": "float"}}."""
    state = _state_with_data()
    types = _body().get("types")
    if not isinstance(types, dict) or not types:
        raise ApiError("Corps attendu : {\"types\": {colonne: type}}.")
    df_new, info = cl.convert_types(state["df"], types)
    return _apply(state, df_new, info)


@bp.route("/cleaning/drop-columns", methods=["POST"])
def cleaning_drop_columns():
    """Corps JSON : {"columns": ["col1", "col2"]} (la cible est protégée)."""
    state = _state_with_data()
    columns = _body().get("columns")
    if not isinstance(columns, list) or not columns:
        raise ApiError("Corps attendu : {\"columns\": [colonnes à supprimer]}.")
    df_new, info = cl.drop_columns(state["df"], columns, target=state["target"])
    return _apply(state, df_new, info)


@bp.route("/cleaning/auto", methods=["POST"])
def cleaning_auto():
    """Nettoyage automatique. Corps JSON optionnel :
    {"drop_dupes": true, "fix_categories": true, "drop_useless": true}."""
    state = _state_with_data()
    body = _body()
    df_new, steps = cl.clean_dataset(
        state["df"], target=state["target"],
        drop_dupes=bool(body.get("drop_dupes", True)),
        fix_categories=bool(body.get("fix_categories", True)),
        drop_useless=bool(body.get("drop_useless", True)))
    return _apply(state, df_new, steps)


@bp.route("/cleaning/reset", methods=["POST"])
def cleaning_reset():
    """Revient au dataset importé (`df_raw`) et efface l'historique de nettoyage."""
    state = _state_with_data()
    if state["df_raw"] is None:
        raise ApiError("Dataset d'origine introuvable : réimportez le fichier.")
    state["history"].clear()
    state.pop("preprocessing_undo", None)
    return _apply(state, state["df_raw"].copy(), [])
