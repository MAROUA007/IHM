import numpy as np
from sklearn.naive_bayes import CategoricalNB, GaussianNB

NAME = "Naïve Bayes"
PARAMS = [
    {"name": "variant", "type": "choice", "default": "gaussian", "options": ["gaussian", "categorical"]},
]


def train(X_train, y_train, params):
    variant = params.get("variant", "gaussian")

    if variant == "gaussian":
        model = GaussianNB()
    elif variant == "categorical":
        values = X_train.to_numpy(dtype=float)
        if (values < 0).any() or not np.all(np.mod(values, 1) == 0):
            raise ValueError("La variante catégorielle demande des attributs entiers ≥ 0 "
                             "(catégories encodées en Label). Pour des attributs numériques "
                             "continus ou normalisés, utilisez la variante gaussienne.")
        model = CategoricalNBSafe(min_categories=(values.max(axis=0) + 1).astype(int))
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
