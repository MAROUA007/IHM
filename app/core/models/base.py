class BaseModel:
    """Interface commune aux 4 modèles (KNN, Naive Bayes, C4.5, CART)."""

    name = "base"

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def predict_proba(self, X):  # optionnel, utile pour la courbe ROC
        raise NotImplementedError
