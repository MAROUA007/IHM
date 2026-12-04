"""
Diagnostic rapide de l'assistant IA.

Utilisation (dans le dossier IHM, avec le venv activé) :

    python test_env.py

Le script vérifie la présence de la clé, affiche le modèle utilisé puis
tente un vrai appel à l'API Gemini. En cas d'échec il affiche l'erreur
technique complète (la clé n'est jamais affichée).
"""

import os
import traceback

from dotenv import load_dotenv

# Charge le .env de la racine du projet (comme le fait app/core/ai_assistant.py).
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
print("API configurée :", bool(api_key))
if api_key:
    # On n'affiche jamais la clé : seulement sa longueur, pour repérer une
    # valeur tronquée ou entourée de guillemets dans le .env.
    print("Longueur de la clé :", len(api_key))
else:
    print("→ Ajoute GEMINI_API_KEY=... dans le fichier .env puis relance.")
    raise SystemExit(1)

# Paquet installé ?
try:
    import google.genai as genai

    print("google-genai :", getattr(genai, "__version__", "version inconnue"))
except ImportError:
    print("→ Le paquet google-genai n'est pas installé : pip install -r requirements.txt")
    raise SystemExit(1)

# Vrai appel, pour voir l'erreur exacte si ça ne marche pas.
from app.core.ai_assistant import MODELE_PAR_DEFAUT, AssistantError, ask_assistant

print("Modèle utilisé :", MODELE_PAR_DEFAUT)
print("Appel de l'API en cours...")

try:
    reponse = ask_assistant("Réponds uniquement par le mot : OK")
    print("SUCCÈS :", reponse)
except AssistantError as erreur:
    print("ÉCHEC (message affiché dans le chat) :", erreur.message)
    # La cause technique réelle est indispensable pour diagnostiquer.
    if erreur.__cause__ is not None:
        traceback.print_exception(type(erreur.__cause__), erreur.__cause__, erreur.__cause__.__traceback__)
    else:
        traceback.print_exception(type(erreur), erreur, erreur.__traceback__)
except Exception:
    traceback.print_exc()
