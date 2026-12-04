/*
 * Widget « Assistant IHM ».
 *
 * - Envoie les questions à POST /api/assistant (jamais directement à l'API).
 * - Garde les 10 derniers messages et les renvoie à chaque appel.
 * - Affiche « L'assistant écrit... » pendant l'attente.
 * - Rend le Markdown de la réponse (gras, listes, code, tableaux, liens).
 */
(function () {
  "use strict";

  var ENDPOINT = "/api/assistant";
  var MAX_HISTORY = 10;          // messages (questions + réponses)
  var MAX_QUESTION_LENGTH = 2000;
  var TIMEOUT_MS = 45000;        // le serveur coupe à 30 s, on garde une marge

  // -------------------------------------------------------------------
  // Rendu Markdown (sans bibliothèque externe)
  // -------------------------------------------------------------------

  function echapperHtml(texte) {
    return String(texte)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Gras, italique, code en ligne et liens (URL http/https uniquement).
  function formaterEnLigne(texte) {
    var codes = [];
    var sortie = texte.replace(/`([^`\n]+)`/g, function (_, code) {
      codes.push(code);
      return "\u0001" + (codes.length - 1) + "\u0001";
    });

    sortie = sortie.replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
    );
    sortie = sortie.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    sortie = sortie.replace(/__([^_\n]+)__/g, "<strong>$1</strong>");
    sortie = sortie.replace(/(^|[\s(])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    sortie = sortie.replace(/(^|[\s(])_([^_\n]+)_/g, "$1<em>$2</em>");

    sortie = sortie.replace(/\u0001(\d+)\u0001/g, function (_, index) {
      return "<code>" + codes[Number(index)] + "</code>";
    });
    return sortie;
  }

  function estLigneTableau(ligne) {
    return /^\|.*\|$/.test(ligne.trim());
  }

  function estSeparateurTableau(ligne) {
    return /^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$/.test(ligne.trim());
  }

  function rendreTableau(lignes) {
    function cellules(ligne) {
      return ligne
        .trim()
        .replace(/^\|/, "")
        .replace(/\|$/, "")
        .split("|")
        .map(function (cellule) {
          return cellule.trim();
        });
    }

    var entete = cellules(lignes[0]);
    var corps = [];
    for (var i = 1; i < lignes.length; i += 1) {
      if (estSeparateurTableau(lignes[i])) {
        continue;
      }
      corps.push(cellules(lignes[i]));
    }

    var html = '<div class="ai-table"><table><thead><tr>';
    html += entete
      .map(function (cellule) {
        return "<th>" + formaterEnLigne(cellule) + "</th>";
      })
      .join("");
    html += "</tr></thead><tbody>";
    html += corps
      .map(function (ligne) {
        return (
          "<tr>" +
          ligne
            .map(function (cellule) {
              return "<td>" + formaterEnLigne(cellule) + "</td>";
            })
            .join("") +
          "</tr>"
        );
      })
      .join("");
    html += "</tbody></table></div>";
    return html;
  }

  function rendreMarkdown(markdown) {
    if (!markdown) {
      return "";
    }

    // 1. On isole les blocs de code pour ne pas les interpréter.
    var blocsCode = [];
    var texte = String(markdown).replace(
      /```[a-zA-Z0-9_+-]*\n?([\s\S]*?)```/g,
      function (_, code) {
        blocsCode.push(code.replace(/\n$/, ""));
        return "\u0000" + (blocsCode.length - 1) + "\u0000";
      }
    );

    // 2. On échappe le HTML : le texte du modèle n'est jamais injecté brut.
    texte = echapperHtml(texte).replace(/\r\n/g, "\n");

    var html = [];
    var paragraphe = [];
    var lignes = texte.split("\n");
    var index = 0;

    function viderParagraphe() {
      if (!paragraphe.length) {
        return;
      }
      html.push(
        "<p>" + formaterEnLigne(paragraphe.join("\n")).replace(/\n/g, "<br>") + "</p>"
      );
      paragraphe = [];
    }

    while (index < lignes.length) {
      var ligne = lignes[index];
      var nue = ligne.trim();

      if (!nue) {
        viderParagraphe();
        index += 1;
        continue;
      }

      // Bloc de code isolé.
      var bloc = nue.match(/^\u0000(\d+)\u0000$/);
      if (bloc) {
        viderParagraphe();
        html.push("<pre><code>" + echapperHtml(blocsCode[Number(bloc[1])]) + "</code></pre>");
        index += 1;
        continue;
      }

      // Titres Markdown (# à ######), rendus de h4 à h6.
      var titre = nue.match(/^(#{1,6})\s+(.*)$/);
      if (titre) {
        viderParagraphe();
        var niveau = Math.min(titre[1].length + 2, 6);
        html.push("<h" + niveau + ">" + formaterEnLigne(titre[2]) + "</h" + niveau + ">");
        index += 1;
        continue;
      }

      // Tableaux « | a | b | ».
      if (estLigneTableau(nue)) {
        viderParagraphe();
        var lignesTableau = [];
        while (index < lignes.length && estLigneTableau(lignes[index])) {
          lignesTableau.push(lignes[index]);
          index += 1;
        }
        html.push(rendreTableau(lignesTableau));
        continue;
      }

      // Listes à puces et listes numérotées.
      var estPuce = /^([-*+•])\s+/.test(nue);
      var estNumero = /^\d+[.)]\s+/.test(nue);
      if (estPuce || estNumero) {
        viderParagraphe();
        var items = [];
        while (index < lignes.length) {
          var courant = lignes[index].trim();
          if (!courant) {
            break;
          }
          var puce = courant.match(/^([-*+•])\s+(.*)$/);
          var numero = courant.match(/^\d+[.)]\s+(.*)$/);
          if (puce) {
            items.push(formaterEnLigne(puce[2]));
          } else if (numero && estNumero) {
            items.push(formaterEnLigne(numero[1]));
          } else {
            break;
          }
          index += 1;
        }
        var balise = estNumero ? "ol" : "ul";
        html.push(
          "<" + balise + ">" +
            items
              .map(function (item) {
                return "<li>" + item + "</li>";
              })
              .join("") +
            "</" + balise + ">"
        );
        continue;
      }

      // Citations.
      if (/^>\s?/.test(nue)) {
        viderParagraphe();
        var citations = [];
        while (index < lignes.length && /^>\s?/.test(lignes[index].trim())) {
          citations.push(lignes[index].trim().replace(/^>\s?/, ""));
          index += 1;
        }
        html.push(
          "<blockquote>" +
            formaterEnLigne(citations.join("\n")).replace(/\n/g, "<br>") +
            "</blockquote>"
        );
        continue;
      }

      // Ligne de séparation.
      if (/^(-{3,}|\*{3,}|_{3,})$/.test(nue)) {
        viderParagraphe();
        html.push("<hr>");
        index += 1;
        continue;
      }

      paragraphe.push(ligne.replace(/\s+$/, ""));
      index += 1;
    }

    viderParagraphe();
    return html.join("");
  }

  // -------------------------------------------------------------------
  // Widget
  // -------------------------------------------------------------------

  function initialiser() {
    var launcher = document.getElementById("ai-launcher");
    var panneau = document.getElementById("ai-panel");
    if (!launcher || !panneau) {
      return;
    }

    var boutonFermer = document.getElementById("ai-close");
    var zoneMessages = panneau.querySelector("[data-assistant-messages]");
    var accueil = panneau.querySelector("[data-assistant-welcome]");
    var formulaire = panneau.querySelector("[data-assistant-form]");
    var champ = panneau.querySelector("[data-assistant-input]");
    var bouton = panneau.querySelector("[data-assistant-send]");
    var indicateur = panneau.querySelector("[data-assistant-typing]");
    var boutonEffacer = panneau.querySelector("[data-assistant-clear]");

    var historique = [];
    var enCours = false;

    // L'assistant appelle toujours le backend Python (/api/assistant).
    // Le mode Démo ne concerne que les autres routes (import, visualisation...).

    function defilerEnBas() {
      zoneMessages.scrollTop = zoneMessages.scrollHeight;
    }

    function ajouterMessage(role, contenu, estErreur) {
      if (accueil) {
        accueil.hidden = true;
      }

      var message = document.createElement("div");
      message.className = "ai-message ai-message--" + role + (estErreur ? " ai-message--error" : "");

      var bulle = document.createElement("div");
      bulle.className = "ai-bubble";

      if (role === "assistant" && !estErreur) {
        bulle.innerHTML = rendreMarkdown(contenu); // texte déjà échappé
      } else {
        bulle.textContent = contenu;
      }

      message.appendChild(bulle);
      zoneMessages.appendChild(message);
      defilerEnBas();
    }

    function afficherIndicateur(visible) {
      if (indicateur) {
        indicateur.hidden = !visible;
      }
      zoneMessages.setAttribute("aria-busy", visible ? "true" : "false");
      defilerEnBas();
    }

    function definirEnCours(valeur) {
      enCours = valeur;
      bouton.disabled = valeur;
      champ.disabled = valeur;
      bouton.textContent = valeur ? "Envoi..." : "Envoyer";
      afficherIndicateur(valeur);
    }

    function adapterHauteur() {
      champ.style.height = "auto";
      champ.style.height = Math.min(champ.scrollHeight, 140) + "px";
    }

    function ouvrir() {
      panneau.hidden = false;
      launcher.hidden = true;
      launcher.setAttribute("aria-expanded", "true");
      champ.focus();
      defilerEnBas();
    }

    function fermer() {
      panneau.hidden = true;
      launcher.hidden = false;
      launcher.setAttribute("aria-expanded", "false");
      launcher.focus();
    }

    function lireJson(reponse) {
      return reponse.json().catch(function () {
        return null;
      });
    }

    // -------------------------------------------------------------------
    // Résumé du dataset pour le mode Démo
    // -------------------------------------------------------------------
    // En mode Démo (API_CONFIG.MOCK), le dataset reste dans le navigateur :
    // le serveur Flask ne le connaît pas. On envoie donc un résumé compact
    // (jamais les lignes du fichier) pour que l'assistant puisse en parler.
    // En mode Réel, le contexte vient du serveur : on n'envoie rien.

    var MAX_CONTEXTE_LOCAL = 3800;

    function resumeDatasetLocal() {
      try {
        if (typeof API_CONFIG === "undefined" || !API_CONFIG.MOCK) {
          return "";
        }

        var brut = sessionStorage.getItem("dm-mock-server");
        if (!brut) {
          return "";
        }

        var etat = JSON.parse(brut);
        var lignes = Array.isArray(etat && etat.data) ? etat.data : [];
        if (!lignes.length) {
          return "";
        }

        var colonnes = Object.keys(lignes[0] || {});
        var parties = [
          "Dataset chargé dans l'application (mode démonstration ; résumé fourni par l'interface).",
          "- Nombre de lignes : " + lignes.length,
          "- Nombre de colonnes : " + colonnes.length,
          "",
          "Colonnes (nom | type | valeurs manquantes | valeurs distinctes | min / moyenne / max) :",
        ];

        colonnes.forEach(function (nom) {
          var manquantes = 0;
          var distinctes = {};
          var numerique = true;
          var nombres = [];

          for (var i = 0; i < lignes.length; i++) {
            var valeur = lignes[i][nom];
            if (
              valeur === null ||
              valeur === undefined ||
              valeur === "" ||
              (typeof valeur === "number" && isNaN(valeur))
            ) {
              manquantes++;
              continue;
            }
            distinctes[valeur] = true;
            if (numerique) {
              var nombre = typeof valeur === "number" ? valeur : Number(String(valeur).replace(",", "."));
              if (isNaN(nombre)) {
                numerique = false;
              } else {
                nombres.push(nombre);
              }
            }
          }

          var ligne =
            "- " + nom +
            " | " + (numerique ? "numérique" : "texte") +
            " | " + manquantes +
            " | " + Object.keys(distinctes).length;

          if (numerique && nombres.length) {
            var somme = 0;
            for (var j = 0; j < nombres.length; j++) {
              somme += nombres[j];
            }
            var arrondir = function (v) {
              return Math.round(v * 100) / 100;
            };
            ligne += " | " + arrondir(Math.min.apply(null, nombres)) +
              " / " + arrondir(somme / nombres.length) +
              " / " + arrondir(Math.max.apply(null, nombres));
          }

          parties.push(ligne);
        });

        // Lignes entièrement dupliquées (on borne le calcul pour les gros fichiers).
        var vues = {};
        var doublons = 0;
        var limite = Math.min(lignes.length, 5000);
        for (var k = 0; k < limite; k++) {
          var cle = JSON.stringify(lignes[k]);
          if (vues[cle]) {
            doublons++;
          } else {
            vues[cle] = true;
          }
        }
        parties.push("", "- Lignes entièrement dupliquées : " + doublons);

        // Colonne cible choisie dans l'application.
        if (etat.target) {
          var classes = {};
          for (var m = 0; m < lignes.length; m++) {
            var classe = lignes[m][etat.target];
            if (classe !== null && classe !== undefined && classe !== "") {
              classes[classe] = true;
            }
          }
          parties.push(
            "- Colonne cible : " + etat.target +
            " (classes : " + Object.keys(classes).slice(0, 10).join(", ") + ")"
          );
        }

        var texte = parties.join("\n");
        if (texte.length > MAX_CONTEXTE_LOCAL) {
          texte = texte.slice(0, MAX_CONTEXTE_LOCAL) + "\n[...résumé tronqué...]";
        }
        return texte;
      } catch (e) {
        // Un résumé absent n'empêche pas la question de partir.
        return "";
      }
    }

    async function envoyer(questionBrute) {
      var question = (questionBrute || "").trim();
      if (!question || enCours) {
        return;
      }

      if (question.length > MAX_QUESTION_LENGTH) {
        ajouterMessage(
          "assistant",
          "Ta question est trop longue (maximum " + MAX_QUESTION_LENGTH + " caractères).",
          true
        );
        return;
      }

      ajouterMessage("user", question);
      champ.value = "";
      adapterHauteur();

      definirEnCours(true);

      // Annulation automatique si le serveur ne répond pas.
      var controleur = new AbortController();
      var minuterie = setTimeout(function () {
        controleur.abort();
      }, TIMEOUT_MS);

      try {
        var reponse = await fetch(ENDPOINT, {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "application/json" },
          body: JSON.stringify({
            question: question,
            history: historique,
            context: resumeDatasetLocal(),
          }),
          signal: controleur.signal,
        });

        var donnees = await lireJson(reponse);

        if (!reponse.ok || !donnees || typeof donnees.answer !== "string") {
          var messageErreur;
          if (reponse.status === 404) {
            // La route n'existe pas : fichier manquant ou blueprint non enregistré.
            messageErreur =
              "La route /api/assistant est introuvable. Vérifie que " +
              "app/routes/ai_assistant_routes.py est présent, qu'il est bien importé " +
              "dans app/routes/__init__.py, puis redémarre Flask.";
          } else {
            messageErreur =
              (donnees && (donnees.error || donnees.message)) ||
              "L'assistant n'a pas pu répondre (code " + reponse.status + ").";
          }
          throw new Error(messageErreur);
        }

        ajouterMessage("assistant", donnees.answer);

        // Historique limité aux 10 derniers messages.
        historique.push({ role: "user", content: question });
        historique.push({ role: "assistant", content: donnees.answer });
        historique = historique.slice(-MAX_HISTORY);
      } catch (erreur) {
        var texteErreur;
        if (erreur && erreur.name === "AbortError") {
          texteErreur = "L'assistant met trop de temps à répondre. Réessaie dans un instant.";
        } else {
          texteErreur =
            (erreur && erreur.message) ||
            "Impossible de contacter l'assistant. Vérifie ta connexion.";
        }
        ajouterMessage("assistant", texteErreur, true);
      } finally {
        clearTimeout(minuterie);
        definirEnCours(false);
        champ.focus();
      }
    }

    launcher.addEventListener("click", ouvrir);
    if (boutonFermer) {
      boutonFermer.addEventListener("click", fermer);
    }

    formulaire.addEventListener("submit", function (evenement) {
      evenement.preventDefault();
      envoyer(champ.value);
    });

    // Entrée envoie, Maj+Entrée ajoute une ligne.
    champ.addEventListener("keydown", function (evenement) {
      if (evenement.key === "Enter" && !evenement.shiftKey) {
        evenement.preventDefault();
        envoyer(champ.value);
      }
    });

    champ.addEventListener("input", adapterHauteur);

    document.addEventListener("keydown", function (evenement) {
      if (evenement.key === "Escape" && !panneau.hidden) {
        fermer();
      }
    });

    if (boutonEffacer) {
      boutonEffacer.addEventListener("click", function () {
        historique = [];
        zoneMessages.querySelectorAll(".ai-message").forEach(function (message) {
          message.remove();
        });
        if (accueil) {
          accueil.hidden = false;
        }
        champ.focus();
      });
    }

    adapterHauteur();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initialiser);
  } else {
    initialiser();
  }
})();
