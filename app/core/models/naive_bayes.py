import numpy as np
from sklearn.naive_bayes import CategoricalNB, GaussianNB

NAME = "Naïve Bayes"
PARAMS = [
    {"name": "variant", "type": "choice", "default": "gaussian", "options": ["gaussian", "categorical"]},
    {"name": "smoothing", "type": "float", "default": 1e-9,
     "label": "var_smoothing (gaussienne) ou alpha de Laplace (catégorielle)"},
]


def train(X_train, y_train, params):
    variant = params.get("variant", "gaussian")
    smoothing = float(params.get("smoothing", 1e-9))

    if variant == "gaussian":
        model = GaussianNB(var_smoothing=smoothing)
    elif variant == "categorical":
        values = X_train.to_numpy(dtype=float)
        if (values < 0).any() or not np.all(np.mod(values, 1) == 0):
            raise ValueError("La variante catégorielle demande des attributs entiers ≥ 0 "
                             "(catégories encodées en Label). Pour des attributs numériques "
                             "continus ou normalisés, utilisez la variante gaussienne.")
        model = CategoricalNBSafe(alpha=max(smoothing, 1e-10),
                                  min_categories=(values.max(axis=0) + 1).astype(int))
    else:
        raise ValueError(f"Variante inconnue : {variant}")

    model.fit(X_train, y_train)
    return model


class CategoricalNBSafe(CategoricalNB):
    def _clip(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, 0, np.asarray(self.min_categories) - 1)

    def predict(self, X):
        return super().predict(self._clip(X))

    def predict_proba(self, X):
        return super().predict_proba(self._clip(X))
