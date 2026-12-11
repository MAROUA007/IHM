from flask import Blueprint, render_template, request

from app.core import evaluation, tuning
from app.core.models import MODELS, TREES, knn
from app.session_store import get_state, has_data
from app.utils import error, fig_to_base64, ok

bp = Blueprint("classification", __name__, url_prefix="/classification")

MAX_DEPTH_CURVE = 20


@bp.route("/")
def index():
    return render_template("classification.html", active="classification", has_data=has_data(),
                           needs_data=True)


def _training_data(state):
    if state["df"] is None:
        raise ValueError("Aucun dataset chargé. Importez d'abord un fichier.")
    if not state["target"]:
        raise ValueError("Définissez d'abord la colonne cible, à l'étape Importer.")
    if state["X_train"] is None:
        raise ValueError("Coupez d'abord le jeu en train et test, à l'étape Prétraiter.")
    X_train, X_test = state["X_train"], state["X_test"]

    text_cols = X_train.select_dtypes(exclude=["number", "bool"]).columns.tolist()
    if text_cols:
        raise ValueError(f"Attributs encore en texte : {', '.join(text_cols)}. "
                         "Encodez les catégories (étape 8) avant d'entraîner.")
    missing = X_train.columns[X_train.isna().any() | X_test.isna().any()].tolist()
    if missing:
        raise ValueError(f"Valeurs manquantes dans : {', '.join(missing)}. "
                         "Complétez-les (étape 6) avant d'entraîner.")
    return X_train.astype(float), X_test.astype(float), state["y_train"], state["y_test"]


@bp.route("/train", methods=["POST"])
def train():
    body = request.get_json(silent=True) or {}
    name, params = body.get("model"), body.get("params") or {}
    if name not in MODELS:
        return error("Modèle inconnu.")
    state = get_state()
    try:
        X_train, X_test, y_train, y_test = _training_data(state)
        model = MODELS[name].train(X_train, y_train, params)
        raw = state["df"].drop(columns=[state["target"]])
        display = raw.loc[X_test.index] if X_test.index.isin(raw.index).all() else None
        ev = evaluation.evaluate(model, X_test, y_test, display=display)
    except ValueError as e:
        return error(str(e))

    title = MODELS[name].NAME
    res = {
        "model": name, "params": params,
        "n_train": len(X_train), "n_test": len(X_test),
        "metrics": ev["metrics"],
        "confusion_matrix": ev["confusion_matrix"],
        "roc_image": fig_to_base64(evaluation.plot_roc(ev["roc"], f"Courbe ROC : {title}"))
        if ev["roc"] else None,
    }
    if name in TREES:
        res["tree_image"] = fig_to_base64(evaluation.plot_tree_fig(model, X_train.columns, f"Arbre {title}"))
        build = (lambda d: MODELS[name].build({**params, "max_depth": d}))
        full_depth = build(None).fit(X_train, y_train).get_depth()
        res["depth_curve"] = evaluation.depth_curve(
            build, X_train, y_train, X_test, y_test, min(full_depth, MAX_DEPTH_CURVE))

    if name == "mlp":
        # loss_curve_ n'existe pas avec le solveur lbfgs
        net = model.named_steps["mlp"]
        res["loss_curve"] = [round(float(v), 5) for v in getattr(net, "loss_curve_", [])]
        res["n_iter"] = int(net.n_iter_)
        res["converged"] = bool(model.converged_)

    state["models"][name] = model
    state["results"][name] = ev["metrics"]
    matrix = {k: v for k, v in ev["confusion_matrix"].items() if k != "examples"}
    details = {"params": params, "confusion_matrix": matrix}
    curve = res.get("depth_curve")
    if curve and curve["depth"]:
        best = max(range(len(curve["depth"])), key=lambda i: curve["accuracy"][i])
        details.update(tree_depth=full_depth, best_depth=curve["depth"][best],
                       best_depth_accuracy=curve["accuracy"][best])
    state.setdefault("eval_details", {})[name] = details
    state.setdefault("cv", {}).pop(name, None)
    return ok(**res)


@bp.route("/k-curve", methods=["POST"])
def k_curve():
    p = request.get_json(silent=True) or {}
    state = get_state()
    try:
        X_train, _X_test, y_train, _y_test = _training_data(state)
        k_min, k_max = int(p.get("k_min", 1)), int(p.get("k_max", 20))
        if k_min < 1 or k_min >= k_max:
            raise ValueError("Il faut 1 ≤ k minimum < k maximum.")
        k_max = min(k_max, int(len(X_train) * 0.8) - 1)
        k_values = [k for k in range(k_min, k_max + 1) if not p.get("odd_only") or k % 2 == 1]
        if not k_values:
            raise ValueError("Aucune valeur de k à tester.")
        build = (lambda k: knn.build({"k": k, "weights": p.get("weights", "uniform"),
                                      "metric": p.get("metric", "euclidean")}))
        curve = evaluation.k_curve(build, X_train, y_train, k_values)
        state["k_curve"] = {"best_k": curve["best_k"], "k_min": k_values[0], "k_max": k_values[-1],
                            "best_accuracy": max(curve["accuracy"])}
        return ok(**curve)
    except ValueError as e:
        return error(str(e))


@bp.route("/tune", methods=["POST"])
def tune():
    model = (request.get_json(silent=True) or {}).get("model")
    if model not in MODELS:
        return error("Modèle inconnu.")
    state = get_state()
    try:
        X_train, _X_test, y_train, _y_test = _training_data(state)
        result = tuning.search(model, X_train, y_train)
    except ValueError as e:
        return error(str(e))
    state.setdefault("tuning", {})[model] = result
    return ok(**result)
