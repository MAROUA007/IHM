import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

NAME = "C4.5"
PARAMS = [
    {"name": "max_depth", "type": "int", "default": None, "label": "profondeur max (vide = sans limite)"},
    {"name": "min_samples_split", "type": "int", "default": 2},
    {"name": "min_gain_ratio", "type": "float", "default": 0.01,
     "label": "gain minimal pour diviser un nœud (min_impurity_decrease)"},
    {"name": "pruning", "type": "bool", "default": True},
]
RANDOM_STATE = 42


def build(params, ccp_alpha=0.0):
    return DecisionTreeClassifier(
        criterion="entropy",
        max_depth=params.get("max_depth") or None,
        min_samples_split=int(params.get("min_samples_split", 2)),
        min_impurity_decrease=float(params.get("min_gain_ratio", 0.0)),
        ccp_alpha=ccp_alpha,
        random_state=RANDOM_STATE,
    )


def train(X_train, y_train, params):
    alpha = choose_pruning_alpha(params, X_train, y_train) if params.get("pruning") else 0.0
    model = build(params, ccp_alpha=alpha)
    model.fit(X_train, y_train)
    return model


def choose_pruning_alpha(params, X_train, y_train, n_candidates=10, cv=5):
    path = build(params).cost_complexity_pruning_path(X_train, y_train)
    alphas = np.unique(np.quantile(path.ccp_alphas[:-1], np.linspace(0, 1, n_candidates))) \
        if len(path.ccp_alphas) > 1 else np.array([0.0])
    cv = max(2, min(cv, int(y_train.value_counts().min())))
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = [cross_val_score(build(params, a), X_train, y_train, cv=folds).mean() for a in alphas]
    best = max(scores)
    return float(max(a for a, s in zip(alphas, scores) if s >= best - 1e-9))
