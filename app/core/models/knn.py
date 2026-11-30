from sklearn.neighbors import KNeighborsClassifier

NAME = "KNN"
PARAMS = [
    {"name": "k", "type": "int", "default": 5, "min": 1, "label": "nombre de voisins"},
    {"name": "weights", "type": "choice", "default": "uniform", "options": ["uniform", "distance"]},
    {"name": "metric", "type": "choice", "default": "euclidean",
     "options": ["euclidean", "manhattan", "minkowski"]},
]


def build(params):
    return KNeighborsClassifier(
        n_neighbors=int(params.get("k", 5)),
        weights=params.get("weights", "uniform"),
        metric=params.get("metric", "euclidean"),
    )


def train(X_train, y_train, params):
    k = int(params.get("k", 5))
    if k < 1:
        raise ValueError("k doit valoir au moins 1.")
    if k > len(X_train):
        raise ValueError(f"k = {k} dépasse le nombre de lignes du train ({len(X_train)}).")
    model = build(params)
    model.fit(X_train, y_train)
    return model
