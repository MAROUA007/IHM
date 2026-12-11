import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score, auc, confusion_matrix, f1_score, precision_score, recall_score, roc_curve,
)
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.preprocessing import label_binarize
from sklearn.tree import plot_tree

import pandas as pd

BLUE, SKY, NAVY = "#2f6fdf", "#8ccbf7", "#0d2147"
CLASS_COLORS = [BLUE, NAVY, SKY, "#5b8def", "#1d4fb8", "#a9c4f5"]


def _metrics(y_true, y_pred):
    kw = {"average": "weighted", "zero_division": 0}
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, **kw),
        "recall": recall_score(y_true, y_pred, **kw),
        "f1": f1_score(y_true, y_pred, **kw),
    }

def _cell(value):
    if pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value)


def _confusion_examples(X_test, y_test, y_pred, classes, limit=20, display=None):
    # display : les mêmes lignes avec leurs valeurs d'origine (avant normalisation), plus lisibles.
    frame = pd.DataFrame(X_test) if display is None else display
    class_index = {label: i for i, label in enumerate(classes)}
    cells = [[[] for _ in classes] for _ in classes]

    for pos, (actual, predicted) in enumerate(zip(y_test, y_pred)):
        if actual not in class_index or predicted not in class_index:
            continue

        rows = cells[class_index[actual]][class_index[predicted]]

        if len(rows) < limit:
            values = frame.iloc[pos].tolist()
            rows.append([
                str(frame.index[pos]),
                *[_cell(value) for value in values],
            ])

    return {"columns": ["Index", *map(str, frame.columns)], "cells": cells}

def evaluate(model, X_test, y_test, display=None):
    y_pred = model.predict(X_test)
    classes = list(model.classes_)
    metrics = _metrics(y_test, y_pred)

    roc = _roc_data(model, X_test, y_test, classes)
    metrics["roc_auc"] = roc["auc"] if roc else None

    return {
        "metrics": metrics,
        "confusion_matrix": {
            "labels": [str(c) for c in classes],
            "matrix": confusion_matrix(y_test, y_pred, labels=classes).tolist(),
            "examples": _confusion_examples(X_test, y_test, y_pred, classes, display=display),
        },
        "roc": roc,
    }


def _roc_data(model, X_test, y_test, classes):
    if not hasattr(model, "predict_proba") or len(classes) < 2:
        return None
    proba = model.predict_proba(X_test)
    if len(classes) == 2:
        fpr, tpr, _ = roc_curve(y_test, proba[:, 1], pos_label=classes[1])
        curves = [{"label": f"Classe {classes[1]}", "fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr)}]
    else:
        y_bin = label_binarize(y_test, classes=classes)
        curves = []
        for i, c in enumerate(classes):
            if y_bin[:, i].sum() == 0:
                continue
            fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
            curves.append({"label": f"Classe {c}", "fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr)})
    if not curves:
        return None
    return {"curves": curves, "auc": float(np.mean([c["auc"] for c in curves]))}


def plot_roc(roc, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, c in enumerate(roc["curves"]):
        ax.plot(c["fpr"], c["tpr"], lw=2, color=CLASS_COLORS[i % len(CLASS_COLORS)],
                label=f"{c['label']} (AUC = {c['auc']:.2f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Aléatoire")
    ax.set_title(title)
    ax.set_xlabel("Taux de faux positifs (FPR)")
    ax.set_ylabel("Taux de vrais positifs (TPR)")
    ax.legend(loc="lower right")
    ax.grid(alpha=.3)
    return fig


def plot_tree_fig(model, feature_names, title, display_depth=3):
    depth = model.get_depth()
    shown = min(depth, display_depth)
    fig, ax = plt.subplots(figsize=(4 + 4 * 2 ** max(shown - 1, 0), 2.2 + 1.8 * shown))
    plot_tree(model, max_depth=shown, feature_names=[str(f) for f in feature_names],
              class_names=[str(c) for c in model.classes_], filled=True, rounded=True,
              fontsize=8, ax=ax)
    more = f" (3 premiers niveaux sur {depth})" if depth > shown else ""
    ax.set_title(f"{title} : profondeur {depth}{more}")
    return fig


def cv_folds(y_train, cv=5):
    """Les mêmes 5 plis partout (courbe de k, élagage, validation croisée, recherche) :
    stratifiés, lignes mélangées, graine fixée. Sinon une même configuration aurait
    deux scores différents selon l'écran."""
    cv = max(2, min(cv, int(y_train.value_counts().min())))
    return StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)


def k_curve(build_model, X_train, y_train, k_values, cv=5):
    folds = cv_folds(y_train, cv)
    accuracies = [cross_val_score(build_model(k), X_train, y_train, cv=folds, scoring="accuracy").mean()
                  for k in k_values]
    best = k_values[int(np.argmax(accuracies))]
    return {"k": list(k_values), "accuracy": [round(a, 4) for a in accuracies], "best_k": best}


def depth_curve(build_model, X_train, y_train, X_test, y_test, max_depth):
    rows = {"depth": [], "accuracy": [], "precision": [], "recall": [], "f1": []}
    for d in range(1, max_depth + 1):
        m = build_model(d).fit(X_train, y_train)
        scores = _metrics(y_test, m.predict(X_test))
        rows["depth"].append(d)
        for k, v in scores.items():
            rows[k].append(round(v, 4))
    return rows


def cross_validate_model(model, X, y, cv=5):
    folds = cv_folds(y, cv)
    cv = folds.get_n_splits()
    scores = cross_validate(clone(model), X, y, cv=folds, scoring=["accuracy", "f1_weighted"])
    acc, f1 = scores["test_accuracy"], scores["test_f1_weighted"]
    return {
        "folds": cv,
        "accuracy_mean": float(acc.mean()), "accuracy_std": float(acc.std()),
        "f1_mean": float(f1.mean()), "f1_std": float(f1.std()),
        "accuracy_scores": [round(float(s), 4) for s in acc],
    }
