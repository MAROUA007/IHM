from app.core.models import c45, cart, knn, naive_bayes

MODELS = {"knn": knn, "nb": naive_bayes, "c45": c45, "cart": cart}
TREES = {"c45", "cart"}
