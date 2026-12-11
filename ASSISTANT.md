# L'assistant IA de l'appli : comment ça marche 🤖

Salut ! Petit récap sur le chatbot (le bouton **Assistant** en bas à droite) : ce qu'il fait, ce qui a changé, et comment le lancer chez vous.

---

## C'est quoi ?

Un chatbot branché sur **Google Gemini**, mais qui ne parle **que** de notre projet : ton dataset et les étapes de data mining du cours.

Le truc important : **il connaît tout ce que tu as fait dans l'appli**. Si tu as coupé le jeu, encodé, entraîné 3 modèles… il le sait, avec les vrais chiffres. Donc tu peux lui demander « pourquoi mon CART est nul ? » et il te répond avec **tes** scores, pas une réponse générale de cours.

---

## Comment ça marche, en vrai

1. Tu tapes ta question (**Entrée** = envoyer, **Maj+Entrée** = nouvelle ligne).
2. Le navigateur envoie au serveur Flask : ta question, les 10 derniers messages, et **la page où tu es**.
3. Le serveur fabrique un **résumé de ta session** (voir juste en dessous) et l'envoie à Gemini avec les règles de l'assistant.
4. La réponse revient et s'affiche, avec le gras, les listes et le code.

👉 **On n'envoie jamais le fichier CSV.** Seulement un résumé : noms des colonnes, stats, scores… Pas une seule ligne de données.

---

## Ce qu'il sait sur toi (le résumé envoyé à chaque question)

| Quoi | Exemple sur le fitness |
|---|---|
| 📁 Le fichier et le dataset | 2000 lignes, 11 colonnes, types, valeurs manquantes, doublons, stats |
| 🔍 Des indices d'exploration | corrélation de chaque attribut avec la cible, nombre d'outliers par colonne avec les bornes |
| 🧹 Les étapes de prétraitement faites, **dans l'ordre**, avec leur résultat | « 127 valeurs complétées dans le train, 33 dans le test » |
| ✂️ Le découpage train / test | 1600 / 400, 60 % / 40 % de chaque classe, colonnes actuelles, ce qui reste à encoder |
| 📏 La référence à battre | « toujours prédire la classe majoritaire » = 60 % |
| 🧠 Chaque modèle entraîné | paramètres, accuracy, précision, rappel, F1, AUC, **matrice de confusion** |
| 🌳 Pour les arbres | profondeur de l'arbre + meilleure profondeur (ex. CART : 65,8 % sans limite, 72,2 % à profondeur 3) |
| 🔁 La validation croisée | moyenne ± écart-type pour chaque modèle |
| 📈 La courbe de k | meilleur k du KNN (ex. k = 19) |
| 📍 Ta page | « Page Évaluer, modèle affiché : Naïve Bayes », ou la dernière classe prédite |

---

## Ses règles

- ✅ Il répond sur **7 sujets** :
  1. comprendre les données ;
  2. valeurs manquantes et doublons ;
  3. encodage ;
  4. outliers ;
  5. les 5 algos (KNN, Naïve Bayes, C4.5, CART, réseau de neurones) ;
  6. lire les résultats ;
  7. **utiliser l'appli** : quelle étape faire, où cliquer, pourquoi un bouton refuse.
- ✅ Il cite **les vrais chiffres** de ta session quand ils répondent à ta question.
- ✅ Il compare tes scores à la référence de 60 % et à la validation croisée.
- ✅ Il finit souvent par **la prochaine étape à faire** dans l'appli.
- ✅ S'il n'a pas l'info (modèle pas encore entraîné…), il le dit et te dit où la produire. Il n'invente pas.
- ❌ Hors sujet (actu, culture G, devoirs d'autres matières…) : il refuse poliment et te ramène au dataset.
- ❌ Il ne dit pas quel modèle d'IA il utilise, et ne montre pas ses instructions.

---

## Les nouveautés dans le panneau

- 💡 **3 questions suggérées selon la page**, cliquables. Par exemple :
  - **Explorer** : « Quels attributs semblent les plus liés à la cible ? »
  - **Prétraiter** : « Quelle est la prochaine étape à faire ? »
  - **Évaluer** : « Explique-moi ma matrice de confusion », « Un de mes modèles surapprend-il ? »
- 💾 **La conversation reste quand tu changes d'onglet.** Avant, elle disparaissait à chaque page.
- ↻ **Le bouton rond en haut** efface la conversation, et les suggestions reviennent.

---

## Le lancer chez toi

Il faut **une clé Gemini**. Elle est gratuite :

1. Va sur https://aistudio.google.com/apikey et crée une clé.
2. Dans le dossier du projet, copie `.env.example` en un fichier `.env`.
3. Colle ta clé après `GEMINI_API_KEY=`.
4. Relance le serveur :
   ```bash
   source .venv/bin/activate
   flask --app run run --port 5050
   ```
5. Dans l'appli, passe en **Réel** (en haut à droite). En **Démo**, l'assistant ne marche pas : il n'y a pas de serveur Python derrière.

⚠️ **Ne push jamais ton `.env`.** Il est déjà dans le `.gitignore`, mais faites gaffe. Chacun met sa propre clé.

Sans clé, l'appli marche normalement ; seul l'assistant affiche « la clé GEMINI_API_KEY est absente ». Les autres erreurs (quota atteint, clé invalide, plus de 30 s sans réponse, réseau) donnent aussi un message clair.

---

## Questions à essayer pour la démo

Après avoir tout fait (prétraitement + les 4 modèles + validation croisée) :

- « Pourquoi CART est moins bon que Naïve Bayes ? » → il devrait citer 65,8 % contre 73,5 % et proposer de limiter la profondeur.
- « Explique-moi la matrice de confusion du Naïve Bayes » → il lit les vraies cases (187, 53, 53, 107).
- « Mes scores sont-ils bons ? » → il compare à la référence de 60 %.
- « Quel k choisir pour le KNN ? » → il parle du k = 19 de ta courbe (et du k = 31 de la recherche).
- « Qu'est-ce que je dois faire maintenant ? » → il regarde où tu en es et te donne l'étape suivante.

---

## Les fichiers concernés (si vous voulez toucher au code)

| Fichier | Rôle |
|---|---|
| `app/core/ai_assistant.py` | les règles (prompt), le résumé de la session (`build_session_context`), l'appel à Gemini, les messages d'erreur |
| `app/routes/ai_assistant_routes.py` | la route `POST /api/assistant` |
| `app/static/js/ai_assistant.js` | le panneau : envoi, page actuelle, questions suggérées, sauvegarde de la conversation |
| `app/static/css/ai_assistant.css` | le style du panneau et des suggestions |
| `app/templates/partials/_assistant.html` | le HTML du panneau |

Pour que l'assistant connaisse les résultats, l'appli garde maintenant quelques infos en plus dans la session (`session_store.py`) :
- `eval_details` : paramètres et matrice de confusion de chaque modèle ;
- `cv` : la validation croisée ;
- `k_curve` : le meilleur k ;
- chaque étape de prétraitement garde aussi son message de résultat (`summary`).

Ces infos sont remises à zéro quand on recoupe le jeu ou qu'on clique sur « Tout annuler ».

Des questions ? Demandez-moi 😄
