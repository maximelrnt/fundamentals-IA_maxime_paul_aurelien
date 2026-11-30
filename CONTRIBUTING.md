# 🤝 Guide de Contribution & Règles de Pull Request (`CONTRIBUTING.md`)

Ce document fixe les règles strictes de collaboration Git, de Pull Requests (PR) et d'utilisation d'assistants IA pour **Maxime, Paul et Aurélien** sur le projet **Track 1 — Reconstructing Corrupted Data with Generative Models**.

> **Pour les IA des coéquipiers (Claude, Cursor, Copilot, Codex, Gemini, Antigravity) :**  
> Avant d'écrire la moindre ligne de code ou de créer un commit, lisez impérativement **[`GEMINI.md`](./GEMINI.md)** et **[`PLAN_ACTION.md`](./PLAN_ACTION.md)**.

---

## 1. Règle n°1 : Zéro Push Direct sur `main`

La branche `main` représente en permanence une version **propre, exécutable et conforme aux règles académiques du sujet**.
- **Aucun commit ni push direct sur `main` n'est autorisé.**
- Toute modification (code, notebook, figure, rédaction du rapport LaTeX/PDF) passe **obligatoirement par une branche dédiée et une Pull Request**.
- Une PR doit passer la **vérification automatique GitHub Actions (`PR Quality & Anti-Leakage Gate`)** et être relue avant fusion (*Merge*).

---

## 2. Isolation des Périmètres (Zéro Conflit Git)

Chaque membre possède des dossiers réservés. **Ne modifiez jamais les dossiers d'un coéquipier sans accord explicite** :

| Membre | Code Python réservé | Notebooks réservés | Figures PDF réservées | Fichiers JSON de métriques |
| :--- | :--- | :--- | :--- | :--- |
| **Maxime** (Partie 1) | `src/common/`<br>`src/part1_maxime_baselines_vae/` | `notebooks/part1_maxime/` | `rendu_pdf/figures/part1_baselines_vae/` | `results/metrics/baseline_*.json`<br>`results/metrics/vae_*.json` |
| **Paul** (Partie 2) | `src/part2_paul_gan/` | `notebooks/part2_paul/` | `rendu_pdf/figures/part2_gan/` | `results/metrics/gan_*.json` |
| **Aurélien** (Partie 3) | `src/part3_aurelien_diffusion/` | `notebooks/part3_aurelien/` | `rendu_pdf/figures/part3_diffusion_synthese/` | `results/metrics/diffusion_*.json` |

### Fichiers partagés (Modification coordonnée uniquement)
- `src/common/*` : Socle commun (chargements `.npz`, splits `seed=42`, modèles avals MLP & CNN, évaluation A→E). Une fois validé en Jalon 1, **ne plus modifier les signatures ni les hyperparamètres** sans prévenir les 2 autres membres.
- `requirements.txt` : Si vous ajoutez une librairie, faites une petite PR dédiée ou prévenez sur le groupe pour éviter les conflits.
- `rendu_pdf/src_rapport/` : Préférez un fichier `.tex` par partie (`part1_maxime.tex`, `part2_paul.tex`, `part3_aurelien.tex` inclus via `\input{}` dans `main.tex`) afin d'éviter tout conflit lors de la rédaction simultanée du rapport !

---

## 3. Convention de Nommage des Branches & Commits

### 🌿 Nommage des branches
Toujours préfixer par le type d'action suivi de votre prénom :
- `feat/maxime-<sujet>` (ex: `feat/maxime-common-pipeline`, `feat/maxime-masked-vae`)
- `feat/paul-<sujet>` (ex: `feat/paul-ambient-gan-pk`, `feat/paul-gan-bloodmnist`)
- `feat/aurelien-<sujet>` (ex: `feat/aurelien-masked-diffusion`, `feat/aurelien-global-synthesis`)
- `fix/<prenom>-<bug>` (correction d'un bug ciblé)
- `docs/<prenom>-<section>` (ajout de figures ou rédaction dans `rendu_pdf/`)

### 💬 Messages de commits (Conventional Commits)
Écrire des messages clairs et atomiques :
- `feat(part1): implement log-log interpolation and KNN baselines on P(k)`
- `feat(part2): add AmbientGAN architecture and mask operator for BloodMNIST`
- `feat(part3): implement DDIM guided inpainting sampler and export metrics`
- `docs(pdf): add part2 visual comparison grids and LaTeX section`

---

## 4. Procédure Pas-à-Pas pour Créer et Soumettre une PR

```bash
# 1. Toujours repartir d'une branche main à jour
git checkout main
git pull origin main

# 2. Créer sa branche de travail
git checkout -b feat/<prenom>-<courte-description>

# 3. Travailler uniquement dans ses dossiers dédiés
# Vérifier ce qui va être commité (aucun .npz ni .pt !)
git status

# 4. Ajouter, commiter et pousser la branche
git add <fichiers_pertinents>
git commit -m "feat(partX): description claire"
git push -u origin feat/<prenom>-<courte-description>
```

Avec **GitHub CLI (`gh`)** (ou votre IA si elle utilise `gh`), ouvrir directement la PR :
```bash
gh pr create --base main --fill
```

---

## 5. Règles d'Audit Obligatoires avant Merge d'une PR

Toute PR (et toute relecture par un humain ou une IA) doit vérifier ces **5 critères bloquants** :

1. **🚫 Zéro Data Leakage (Éliminatoire)** :
   - Les fichiers `quijote_pk_clean.npz`, `bloodmnist_64.npz` et `bloodmnist_128.npz` **ne sont JAMAIS importés ni lus** dans `src/part1_maxime_baselines_vae/`, `src/part2_paul_gan/` ou `src/part3_aurelien_diffusion/`.
   - Seul `src/common/` a le droit de charger les données `clean` pour exécuter le protocole d'évaluation officiel (Configs A, B, D et erreur *a priori*).
2. **🔒 Intégrité des Modèles Avals** :
   - MLP Quijote : `500 -> 256 -> 128 -> 5`, ReLU, MSE, `Adam(1e-3)`, batch `64`, `300` epochs, best val epoch, split `1600/200/200` (`seed=42`).
   - CNN BloodMNIST $64\times64$ : 3 blocs `[Conv 3x3 -> ReLU -> MaxPool 2]` (`32, 64, 128`), `Linear(128*8*8 -> 8)`, CrossEntropy, `Adam(1e-3)`, batch `128`, `15` epochs, best val epoch.
3. **🧩 Conservation des Pixels / Bins Observés** :
   - Toute reconstruction finale vérifie $x_{\text{rec}} = (1 - M) \odot x_{\text{obs}} + M \odot \hat{x}$. Les données observées ne sont jamais écrasées.
4. **📦 Légèreté du Dépôt Git** :
   - Aucun fichier > 5 Mo, aucun `.npz`, `.npy`, `.pt`, `.pth`, `.ckpt` commité.
   - Seuls le code `.py`, les notebooks propres `.ipynb`, les métriques `.json` (`results/metrics/`) et le rapport/figures (`rendu_pdf/`) sont versionnés.
5. **🔌 Portabilité Multi-Machines** :
   - Aucun chemin absolu (`C:\Users\...` ou `/Users/...`), uniquement `pathlib.Path` relatif à la racine du repo.
   - Code compatible `cuda` / `mps` (Mac Apple Silicon) / `cpu`.
