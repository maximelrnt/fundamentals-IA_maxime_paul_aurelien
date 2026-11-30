# 🤖 Instructions Multi-Agents IA (`AGENTS.md`)

Bienvenue à l'agent IA qui inspecte ce dépôt pour **Maxime**, **Paul** ou **Aurélien** !

Afin d'éviter toute duplication et de garantir que les 3 IA de l'équipe suivent **exactement les mêmes contraintes scientifiques, architecturales et Git**, la source de vérité unique est répartie dans ces 3 fichiers que **tu DOIS lire intégralement avant toute action** :

1. 📜 **[`GEMINI.md`](./GEMINI.md)** — **Règles scientifiques inviolables & Spécifications techniques** :
   - **ZÉRO DATA LEAKAGE** : interdiction formelle d'utiliser `quijote_pk_clean.npz` ou `bloodmnist_{64,128}.npz` hors des fonctions d'évaluation de `src/common/`. Tous les modèles (Baselines, VAE, GAN, Diffusion) s'entraînent **uniquement sur les données corrompues**.
   - Architectures et hyperparamètres **strictement figés** des modèles avals (MLP 500→256→128→5 et CNN 3 blocs 32/64/128).
   - Conservation des valeurs observées : $x_{\text{rec}} = (1 - M) \odot x_{\text{obs}} + M \odot \hat{x}$, et erreur *a priori* évaluée uniquement sur $M = 1$.
   - Contrat d'interface JSON dans `results/metrics/`.

2. 🗺️ **[`PLAN_ACTION.md`](./PLAN_ACTION.md)** — **Répartition exacte des 3 parties (Code + Soutenance orale)** :
   - Identifie immédiatement quel utilisateur tu assistes :
     - **Maxime (Partie 1)** : `src/common/` + `src/part1_maxime_baselines_vae/` + `notebooks/part1_maxime/` (Socle A/B/C, Baselines, Masked VAE).
     - **Paul (Partie 2)** : `src/part2_paul_gan/` + `notebooks/part2_paul/` (GAN sur données corrompues type AmbientGAN / MisGAN).
     - **Aurélien (Partie 3)** : `src/part3_aurelien_diffusion/` + `notebooks/part3_aurelien/` (Diffusion sur données corrompues + Synthèse comparative globale A→E & 5 questions clés).

3. 🔀 **[`CONTRIBUTING.md`](./CONTRIBUTING.md)** — **Protocole Git & Règles de Pull Request** :
   - **Ne pousse jamais directement sur `main`.** Crée toujours une branche `feat/<prenom>-<sujet>`, `fix/<prenom>-<sujet>` ou `docs/<prenom>-<sujet>` et passe par une Pull Request.
   - Ne modifie **jamais** les dossiers réservés aux deux autres coéquipiers.
   - Ne commite aucun fichier `.npz` ou `.pt`/`.pth` (vérifiés automatiquement par la CI GitHub Actions `.github/workflows/pr-checks.yml`).
   - Supporte systématiquement `cuda`, `mps` (Apple Silicon) et `cpu`, et utilise uniquement des chemins relatifs (`pathlib.Path`).
   - Place les figures finales et sections du rapport dans `rendu_pdf/`.

4. **Interdiction stricte des emojis** :
   - Ne mets **jamais d'emoji quel qu'il soit** (ni dans le code, ni dans les commentaires/docstrings, ni dans les notebooks, ni dans les messages de commit, ni dans les descriptions de Pull Requests, ni dans la documentation ou les réponses).
