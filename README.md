## Installation

```bash
python -m venv .venv #si le doc .venv ne s'affiche pas
# Windows PowerShell : .venv\Scripts\Activate.ps1
# Linux / Mac        : source .venv/bin/activate
pip install -r requirements.txt
pip install flask
python run.py
```

Ouvrir http://127.0.0.1:5000

## Architecture

- `app/core/` : logique data mining pure (aucun import Flask)
- `app/routes/` : un blueprint par page (reçoit la requête, appelle `core/`, renvoie HTML ou JSON)
- `app/templates/` : pages Jinja2
- `app/static/` : CSS et JavaScript (un fichier JS par page)
- `app/session_store.py` : état serveur par utilisateur (dataset, modèles, scalers...)


## Prétraitement : ##
**Tout ce qui apprend une statistique (moyenne, bornes IQR, catégories, min/max) se calcule sur le train uniquement, puis s'applique au test.**

| Tâche                                                    | Fichier                              |
|----------------------------------------------------------|--------------------------------------|
| Visualisation (infos, stats, graphiques)                 | `app/core/exploration.py`            |
| Nettoyage (doublons, catégories, colonnes inutiles)      | `app/core/preprocessing/cleaning.py` |
| Séparation train / test                                  | `app/core/split.py`                  |
| Valeurs manquantes, outliers, encodage, normalisation    | `app/core/preprocessing/transform.py`|
| Historique  (pour la partie prediction)                  | `app/core/preprocessing/history.py`  |

## Import et structure : ##
**Les données et les modèles sont stockés dans l'état de session (`get_state()`), jamais dans des variables globales.**

| Tâche                                         | Fichier                      |
|-----------------------------------------------|------------------------------|
| Lecture CSV / Excel (une feuille) / ARFF      | `app/core/loader.py`         |
| État partagé (dataset, split, modèles, etc.)  | `app/session_store.py`       |
| Interface commune des modèles                 | `app/core/models/base.py`    |

## Classification : ##
**Chaque modèle expose `train(X_train, y_train, params)` qui retourne un objet avec `predict` (et `predict_proba` si possible), et une liste `PARAMS` décrivant ses paramètres pour l'interface.**

| Tâche                                              | Fichier                            |
|----------------------------------------------------|------------------------------------|
| KNN (k, distance, poids)                           | `app/core/models/knn.py`           |
| Naïve Bayes (Gaussian / Multinomial / Categorical) | `app/core/models/naive_bayes.py`   |
| Arbre C4.5 (entropie / gain ratio)                 | `app/core/models/c45.py`           |
| Arbre CART (Gini)                                  | `app/core/models/cart.py`          |

## Évaluation : ##
**On évalue toujours sur `X_test` / `y_test`. `evaluate(model, X_test, y_test)` retourne un dictionnaire avec les clés `accuracy`, `precision`, `recall`, `f1`, `confusion_matrix`, `report`.**

| Tâche                                                          | Fichier                  |
|----------------------------------------------------------------|--------------------------|
| Métriques, matrice de confusion, rapport de classification     | `app/core/evaluation.py` |
| Validation croisée, courbe ROC (si binaire)                    | `app/core/evaluation.py` |
| Tableau comparatif des 4 modèles                               | `app/core/evaluation.py` |

## Prédiction : ##
**La saisie de l'utilisateur subit le même prétraitement que le train : on rejoue `history` avec `.transform()`, jamais de nouveau `fit`.**

| Tâche                                              | Fichier                              |
|----------------------------------------------------|--------------------------------------|
| Prétraitement de la saisie puis `predict`          | `app/core/prediction.py`             |
| Rejeu des étapes de prétraitement                  | `app/core/preprocessing/history.py`  |

## Interface (HTML / CSS / JS) : ##
**Un onglet = une route + un template + un fichier JS. Les membres interface appellent les fonctions de `core/`, sans les modifier.**

| Onglet     | Route                                    | Template                       | JS                           |
|------------|------------------------------------------|--------------------------------|------------------------------|
| Importer   | `app/routes/import_routes.py`            | `templates/import.html`        | `static/js/import.js`        |
| Explorer   | `app/routes/visualisation_routes.py`     | `templates/visualisation.html` | `static/js/visualisation.js` |
| Prétraiter | `app/routes/preprocessing_routes.py`     | `templates/preprocessing.html` | `static/js/preprocessing.js` |
| Entraîner  | `app/routes/classification_routes.py`    | `templates/classification.html`| `static/js/classification.js`|
| Évaluer    | `app/routes/evaluation_routes.py`        | `templates/evaluation.html`    | `static/js/evaluation.js`    |
| Prédire    | `app/routes/prediction_routes.py`        | `templates/prediction.html`    | `static/js/prediction.js`    |

Styles communs : `static/css/style.css`. Layout et barre de navigation : `templates/base.html` et `templates/partials/_topbar.html`.

## Tests : ##
**section test personnel for yall to try if you code work. a ne pas push sur le git!!!**


## Frontend : ce qu'il faut savoir ##
- `templates/base.html` : coque commune (barre du haut, vue d'ensemble du dataset, toasts). Chaque page remplit les blocs `heading`, `head_actions`, `subtitle`, `content`, `scripts`.
- `templates/partials/_overview.html` : vue d'ensemble (une barre par colonne : bleu = numérique, bleu ciel = catégoriel, hachures = manquant, navy = cible).
- `static/js/api.js` : toutes les routes JSON appelées par l'interface (tableau « Routes JSON » ci-dessous).
  - `MOCK: true` (par défaut) : un faux backend dans le navigateur, pour tester l'interface sans Python. Le dataset est gardé dans `sessionStorage` entre les pages.
  - `MOCK: false` : appels réels vers Flask (`app/routes/*_routes.py`).
- `static/js/main.js` : helpers partagés (`getJSON`, `postJSON`, `postForm`, `toast`, `run`, `fillSelect`...) et l'état de l'interface (`state`, gardé entre les pages). Chaque page branche ses fonctions dans `PAGE.init`, `PAGE.refresh`, `PAGE.onOverview`.
- Les pages qui ont besoin d'un dataset passent `needs_data=True` à `render_template` : un message « Aucun dataset chargé » s'affiche sinon.

## Routes JSON (backend) ##
Chaque route renvoie du JSON ; en cas d'erreur `{"error": "message"}` (affiché en toast). Helpers : `app/utils.py` (`ok`, `error`, `df_info`, `fig_to_base64`, `require_data`).

| Route | Fichier | État |
|-------|---------|------|
| `POST /import/upload`, `POST /import/target` | `import_routes.py` + `core/loader.py` | fait |
| `GET /visualisation/overview`, `/plot`, `/correlation` | `visualisation_routes.py` + `core/exploration.py` | fait |
| `GET /preprocessing/categories` | `preprocessing_routes.py` | fait |
| `POST /preprocessing/split`, `/reset` | `preprocessing_routes.py` + `core/split.py` | fait |
| `POST /preprocessing/types`, `analyze`, `drop_attributes`, `duplicates`, `standardize` | `core/preprocessing/cleaning.py` | **à faire** |
| `POST /preprocessing/missing`, `outliers`, `encoding`, `normalization` | `core/preprocessing/transform.py` + `history.py` | **à faire** (fit sur X_train, transform sur X_train et X_test) |
| `POST /classification/train`, `/k-curve` | `classification_routes.py` + `core/models/` + `core/evaluation.py` | fait |
| `GET /prediction/schema`, `POST /prediction/predict` | `prediction_routes.py` + `core/prediction.py` | **à faire** |

Une étape de prétraitement s'ajoute dans le dictionnaire `STEPS` de `preprocessing_routes.py` : une fonction `(state, params)` qui renvoie `ok(**df_info(df, message=...))`.
Le mode démo (`MOCK: true`) montre la forme exacte de chaque réponse attendue.

Modèles (cours TP2 / TP3) : KNN = `KNeighborsClassifier`, Naïve Bayes = `GaussianNB` / `CategoricalNB`, CART = `DecisionTreeClassifier(criterion="gini")`,
C4.5 = `DecisionTreeClassifier(criterion="entropy")` (approximation du cours : gain d'information au lieu du gain ratio). Métriques en `average="weighted"`,
courbe du k en validation croisée (cv=5) sur le train.
