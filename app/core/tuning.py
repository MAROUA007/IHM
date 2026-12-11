"""Recherche automatique des meilleurs paramètres (grille + validation croisée).

Chaque combinaison est notée par validation croisée stratifiée à 5 plis sur le TRAIN
seulement : le test reste intact pour l'évaluation finale. Les paramètres renvoyés ont
les mêmes noms que ceux de l'interface, pour pouvoir être réutilisés tels quels.
Logique pure : aucun import Flask.
"""
from itertools import product
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB

from app.core.models import c45, cart, knn, mlp

CV_FOLDS = 5
TOP = 5


def _grid(**axes):
    names = list(axes)
    return [dict(zip(names, values)) for values in product(*axes.values())]


def _knn_grid(n_train):
    k_max = max(1, min(61, int(n_train * 0.8) - 1))
    return _grid(k=list(range(1, k_max + 1, 2)), weights=["uniform", "distance"],
                 metric=["euclidean", "manhattan"])


GRIDS = {
    "knn": _knn_grid,
    "nb": lambda n: _grid(variant=["gaussian"], smoothing=[1e-12, 1e-9, 1e-6, 1e-4, 1e-2, 0.05, 0.1, 0.2, 0.5, 1.0]),
    "c45": lambda n: _grid(max_depth=[None, 2, 3, 4, 5, 6, 8, 10], min_samples_split=[2, 10, 30],
                           min_gain_ratio=[0.0, 0.001, 0.005, 0.01], pruning=[False]),
    "cart": lambda n: _grid(criterion=["gini", "entropy"], max_depth=[None, 2, 3, 4, 5, 6, 8, 10],
                            min_samples_split=[2], min_samples_leaf=[1, 5, 10, 20]),
    "mlp": lambda n: _grid(hidden_layers=["16", "32", "64,32"], activation=["relu", "tanh"],
                           alpha=[1e-4, 1e-2, 0.1, 1.0, 3.0, 10.0], solver=["adam"], learning_rate=[1e-2],
                           max_iter=[300], early_stopping=[True]),
}

BUILDERS = {
    "knn": knn.build,
    "nb": lambda p: GaussianNB(var_smoothing=float(p["smoothing"])),
    "c45": lambda p: c45.build(p),
    "cart": cart.build,
    "mlp": mlp.build,
}

GRID_LABELS = {
    "knn": "k impair de 1 à 61, vote égal ou pondéré, distance euclidienne ou Manhattan",
    "nb": "variante gaussienne, lissage de 1e-12 à 1",
    "c45": "profondeur (sans limite, 2 à 10), échantillons min. pour diviser, gain minimal ; sans élagage",
    "cart": "critère Gini ou entropie, profondeur (sans limite, 2 à 10), échantillons min. par feuille",
    "mlp": "couches cachées (16, 32 ou 64-32 neurones), activation ReLU ou tanh, régularisation L2 de 0,0001 à 10, arrêt anticipé",
}


def search(model, X_train, y_train, cv=CV_FOLDS):
    """Essaie toutes les combinaisons de la grille du modèle ; renvoie la meilleure et le top 5."""
    if model not in GRIDS:
        raise ValueError("Modèle inconnu.")
    cv = max(2, min(cv, int(y_train.value_counts().min())))
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    start = perf_counter()
    rows = []
    for params in GRIDS[model](len(X_train)):
        scores = cross_val_score(BUILDERS[model](params), X_train, y_train, cv=folds, scoring="accuracy")
        rows.append({"params": params, "mean": float(np.mean(scores)), "std": float(np.std(scores))})
    rows.sort(key=lambda r: (-round(r["mean"], 4), r["std"]))
    return {
        "model": model,
        "best_params": rows[0]["params"],
        "best_score": rows[0]["mean"],
        "best_std": rows[0]["std"],
        "top": rows[:TOP],
        "n_combinations": len(rows),
        "folds": cv,
        "grid": GRID_LABELS[model],
        "seconds": round(perf_counter() - start, 1),
    }
