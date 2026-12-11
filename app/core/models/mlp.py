import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NAME = "Réseau de neurones"
PARAMS = [
    {"name": "hidden_layers", "type": "text", "default": "64,32",
     "label": "neurones par couche cachée, séparés par des virgules"},
    {"name": "activation", "type": "choice", "default": "relu", "options": ["relu", "tanh", "logistic"]},
    {"name": "solver", "type": "choice", "default": "adam", "options": ["adam", "sgd", "lbfgs"]},
    {"name": "learning_rate", "type": "float", "default": 1e-2, "label": "pas d'apprentissage"},
    {"name": "alpha", "type": "float", "default": 1e-4, "label": "régularisation L2"},
    {"name": "max_iter", "type": "int", "default": 300, "min": 10, "label": "itérations maximum"},
    {"name": "early_stopping", "type": "bool", "default": False, "label": "arrêt anticipé"},
]

MAX_LAYERS = 5
MAX_NEURONS = 512


def _layers(text):
    try:
        sizes = tuple(int(s) for s in str(text).replace(" ", "").split(",") if s)
    except ValueError:
        raise ValueError("Couches cachées : entiers séparés par des virgules, par exemple 64,32.")
    if not 1 <= len(sizes) <= MAX_LAYERS or any(not 1 <= n <= MAX_NEURONS for n in sizes):
        raise ValueError(f"Utilisez 1 à {MAX_LAYERS} couches de 1 à {MAX_NEURONS} neurones.")
    return sizes


def build(params):
    """Standardisation (moyenne 0, écart-type 1, apprise sur le train) puis réseau.

    La standardisation est interne au modèle : elle s'applique aussi à la validation croisée
    et à la page Prédiction, et elle couvre les colonnes que le prétraitement ne normalise pas
    (par exemple les attributs encodés en label).
    """
    net = MLPClassifier(
        hidden_layer_sizes=_layers(params.get("hidden_layers", "64,32")),
        activation=params.get("activation", "relu"),
        solver=params.get("solver", "adam"),
        learning_rate_init=float(params.get("learning_rate", 1e-2)),
        alpha=float(params.get("alpha", 1e-4)),
        max_iter=int(params.get("max_iter", 300)),
        early_stopping=bool(params.get("early_stopping", False)),
        random_state=42,
    )
    return Pipeline([("scaler", StandardScaler()), ("mlp", net)])


def train(X_train, y_train, params):
    model = build(params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_train, y_train)
    model.converged_ = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model
