from app.core.models import c45, cart, knn, mlp, naive_bayes

MODELS = {"knn": knn, "nb": naive_bayes, "c45": c45, "cart": cart, "mlp": mlp}
TREES = {"c45", "cart"}
