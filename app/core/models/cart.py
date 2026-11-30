from sklearn.tree import DecisionTreeClassifier

NAME = "CART"
PARAMS = [
    {"name": "criterion", "type": "choice", "default": "gini", "options": ["gini", "entropy"]},
    {"name": "max_depth", "type": "int", "default": None, "label": "profondeur max (vide = sans limite)"},
    {"name": "min_samples_split", "type": "int", "default": 2},
    {"name": "min_samples_leaf", "type": "int", "default": 1},
]
RANDOM_STATE = 42


def build(params):
    return DecisionTreeClassifier(
        criterion=params.get("criterion", "gini"),
        max_depth=params.get("max_depth") or None,
        min_samples_split=int(params.get("min_samples_split", 2)),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        random_state=RANDOM_STATE,
    )


def train(X_train, y_train, params):
    model = build(params)
    model.fit(X_train, y_train)
    return model
