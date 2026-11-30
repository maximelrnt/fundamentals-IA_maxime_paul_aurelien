# 🧬🌌 Reconstructing Corrupted Data with Generative Models (Track 1)

> **Cours :** *Introduction to Generative AI*  
> **Équipe :** **Maxime**, **Paul** & **Aurélien**  
> **Dépôt GitHub :** [maximelrnt/fundamentals-IA_maxime_paul_aurelien](https://github.com/maximelrnt/fundamentals-IA_maxime_paul_aurelien/)

---

## 🎯 Objectif du Projet

Dans les applications réelles (capteurs endommagés, mesures manquantes, régions masquées), les modèles prédictifs entraînés sur des données propres échouent brutalement. Ce projet explore la **reconstruction de données fortement corrompues** à l'aide de trois grandes familles de modèles génératifs (**VAE, GAN, Diffusion**) comparées à des baselines classiques, sur deux domaines très différents :

1. **Tabulaire — Cosmologie (`Quijote` Matter Power Spectra $P(k)$)** :
   - $2\,000$ simulations N-corps sur $500$ bins de nombres d'onde $k \in [0.0089, 3.15]\,h/\text{Mpc}$.
   - **Corruption** : $350$ à $400$ bins supprimés aléatoirement par spectre ($\approx \mathbf{75\%}$ **de valeurs `NaN`**).
   - **Tâche aval** : Régression par **MLP** des $5$ paramètres cosmologiques ($\Omega_m, \Omega_b, h, n_s, \sigma_8$) — Métrique : **$R^2$ par paramètre**.
2. **Images — Imagerie Médicale (`BloodMNIST` $64\times64$)** :
   - $17\,092$ images microscopiques RGB de cellules sanguines réparties en $8$ classes (`11 959` train / `1 712` val / `3 421` test).
   - **Corruption** : $\approx \mathbf{50\%}$ **de pixels manquants** (un bloc carré central couvrant $b \sim \mathcal{U}(0.23, 0.27)$ + bruit impulsionnel aléatoire hors bloc $p \sim \mathcal{U}(0.23, 0.27)$, mis à `0` avec masque booléen fourni).
   - **Tâche aval** : Classification par **CNN** ($8$ classes) — Métriques : **Accuracy** et **Macro-F1**.

> [!IMPORTANT]
> **Règle absolue du sujet (Zéro Data Leakage) :**  
> Tous les modèles de reconstruction (baselines comme modèles génératifs VAE, GAN, Diffusion) sont **entraînés exclusivement sur les données corrompues**. Les données propres (`*_clean.npz`, `bloodmnist_64.npz`) ne sont utilisées **que pour l'évaluation** (table de référence A/B/D et métriques *a priori*).

---

## 👥 Répartition du Travail & de la Soutenance Orale (3 Parties)

Nous avons adopté un découpage vertical **par famille de modèles génératifs** reposant sur un socle d'évaluation commun figé, permettant à chacun de maîtriser sa méthode sur les deux modalités (1D Cosmologie + 2D Médical), d'éviter les conflits Git en Pull Request, et de structurer naturellement l'oral en **3 parties d'égale durée** :

| Partie | Responsable | Périmètre Technique (Code & Expériences) | Partie Soutenance Orale (1/3 chacun) |
| :---: | :---: | :--- | :--- |
| **Partie 1** | **Maxime** | • Socle commun (`src/common/` : splits, MLP, CNN, Configs **A/B/C**, pipeline d'évaluation **D/E**)<br>• Baselines ($P(k)$ : Mean, KNN, Interpolation $\log-\log$ ; Images : Mean, OpenCV `inpaint`)<br>• **Masked VAE** (1D sur $P(k)$ & 2D sur BloodMNIST) | Introduction, protocole aval A/B/C, analyse des baselines (succès tabulaire vs flou image) et approche probabiliste par **VAE masqué** |
| **Partie 2** | **Paul** | • **GAN sur données corrompues** (approche *AmbientGAN / MisGAN* avec opérateur de corruption devant le discriminateur)<br>• Architectures 1D ($P(k)$) & 2D PatchGAN/U-Net (BloodMNIST)<br>• Évaluation *a priori* et *a posteriori* (**D/E**) | Défi théorique de l'apprentissage adversarial sans données propres, architectures **GAN masquées**, gain en netteté visuelle vs hallucinations |
| **Partie 3** | **Aurélien** | • **Modèles de Diffusion sur données corrompues** (*Masked Score Matching / Ambient Diffusion* + inpainting guidé DDIM)<br>• Architectures 1D ($P(k)$) & U-Net 2D (BloodMNIST)<br>• **Synthèse comparative globale** & réponse aux 5 questions clés | Reconstruction itérative par **Diffusion**, benchmark global A→E (VAE vs GAN vs Diffusion), récupérabilité cosmologique et **risques métier** |

👉 Voir le détail complet des tâches et jalons dans [**PLAN_ACTION.md**](./PLAN_ACTION.md).

---

## 🗂️ Architecture du Dépôt

```text
fundamentals-IA_maxime_paul_aurelien/
├── README.md                          # Présentation générale, installation & workflow Git PR
├── PLAN_ACTION.md                     # Plan d'action détaillé, modalités techniques & découpage oral
├── CONTRIBUTING.md                    # Règles strictes de Pull Request, branches & anti-conflits
├── GEMINI.md                          # Règles scientifiques & contexte projet (Gemini / Antigravity)
├── AGENTS.md / CLAUDE.md / .cursorrules # Points d'entrée synchronisés pour les IA des 3 membres
├── requirements.txt                   # Dépendances Python reproductibles
├── .github/
│   ├── workflows/pr-checks.yml        # CI auto : bloque data leakage, .npz/.pt lourds & chemins absolus
│   ├── pull_request_template.md       # Checklist PR obligatoire avant merge
│   └── CODEOWNERS                     # Attribution claire des périmètres par membre
│
├── data/                              # Données .npz locales (ignorées par Git, voir data/README.md)
│   └── README.md
│
├── src/                               # Code source modulaire (1 dossier par membre = 0 conflit Git)
│   ├── common/                        # Socle partagé : data loaders, MLP, CNN, métriques A->E
│   ├── part1_maxime_baselines_vae/    # Baselines + Masked VAE (Tabulaire & Images)
│   ├── part2_paul_gan/                # AmbientGAN / MisGAN (Tabulaire & Images)
│   └── part3_aurelien_diffusion/      # Masked Diffusion / DDIM (Tabulaire & Images)
│
├── notebooks/                         # Notebooks d'expérimentation et de visualisation séparés
│   ├── part1_maxime/
│   ├── part2_paul/
│   └── part3_aurelien/
│
├── results/                           # Résultats d'évaluation légers versionnés & caches locaux
│   ├── metrics/                       # Fichiers .json standardisés (scores A, B, C, D, E, Recovery)
│   ├── reconstructions/               # Fichiers .npz reconstruits (ignorés par Git)
│   └── checkpoints/                   # Poids .pt des modèles (ignorés par Git)
│
└── rendu_pdf/                         # 📄 EMPLACEMENT DÉDIÉ AU RENDU PDF & SLIDES
    ├── README.md                      # Instructions de compilation et conventions des figures
    ├── Rapport_Track1_Maxime_Paul_Aurelien.pdf   # <-- Livrable PDF final déposé ici
    ├── Slides_Soutenance_Maxime_Paul_Aurelien.pdf
    ├── src_rapport/main.tex           # Sources LaTeX structurées en 3 parties
    └── figures/                       # Figures haute définition (sous-dossiers par partie)
```

---

## ⚙️ Installation & Démarrage Rapide

```bash
# 1. Cloner le dépôt
git clone https://github.com/maximelrnt/fundamentals-IA_maxime_paul_aurelien.git
cd fundamentals-IA_maxime_paul_aurelien

# 2. Créer et activer un environnement virtuel (Python 3.10+)
python -m venv .venv
# Windows (PowerShell) :
.\.venv\Scripts\Activate.ps1
# Linux / macOS :
source .venv/bin/activate

# 3. Installer les dépendances
pip install -r requirements.txt
```

Ensuite, téléchargez les fichiers `.npz` depuis le SharePoint du cours et placez-les dans le dossier [`data/`](./data/README.md).

---

## 🔀 Workflow Collaboratif à 3 (Pull Requests & Multi-IA)

> 🤖 **Onboarding pour Paul, Aurélien et vos IA respectives (Claude, Cursor, Copilot, Gemini, Codex)** :  
> Demandez simplement à votre IA : *« Lis `AGENTS.md`, `GEMINI.md`, `PLAN_ACTION.md` et `CONTRIBUTING.md` et résume ma partie ainsi que les règles à respecter »*. Tous les fichiers de configuration multi-agents (`GEMINI.md`, `AGENTS.md`, `CLAUDE.md`, `.cursorrules`) sont synchronisés pour empêcher toute erreur méthodologique ou conflit Git.

Nous travaillons **exclusivement via branches dédiées + Pull Requests** vers `main` (**zéro push direct sur `main`**) — voir toutes les règles dans [**CONTRIBUTING.md**](./CONTRIBUTING.md) :

1. **Nommage strict des branches** :
   - `feat/maxime-<sujet>` (ex. `feat/maxime-common-downstream`, `feat/maxime-vae`)
   - `feat/paul-<sujet>` (ex. `feat/paul-gan-pk`, `feat/paul-gan-bloodmnist`)
   - `feat/aurelien-<sujet>` (ex. `feat/aurelien-diffusion`, `feat/aurelien-final-synthesis`)
   - `docs/<prenom>-<sujet>` pour la rédaction et l'ajout de figures dans `rendu_pdf/`.
2. **Cycle standard d'une contribution** :
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/<prenom>-<fonctionnalite>
   # ... développement UNIQUEMENT dans son dossier dédié ...
   git add <fichiers>
   git commit -m "feat(partX): description claire de l'ajout"
   git push -u origin feat/<prenom>-<fonctionnalite>
   gh pr create --base main --fill
   ```
3. **Garde-fous automatiques & Revue de Pull Request** :
   - **GitHub Actions (`pr-checks.yml`)** vérifie automatiquement sur chaque PR :
     1. Qu'aucun fichier `.npz`, `.npy`, `.pt`, `.pth` ou > 10 Mo n'est commité.
     2. Qu'aucun module de `src/part1_...`, `src/part2_...` ou `src/part3_...` ne lit `quijote_pk_clean.npz` ou `bloodmnist_{64,128}.npz` (**Anti-Data-Leakage**).
     3. Qu'aucun chemin absolu personnel (`C:\Users\...`, `/Users/...`) n'est présent dans `src/`.
     4. Que la syntaxe Python de tous les modules compile sans erreur.
   - **Validation croisée** : remplir `.github/pull_request_template.md` et faire relire par au moins 1 coéquipier (ou son IA auditrice) avant de merger.
   - **Zéro conflit garanti** : chacun code dans son sous-dossier réservé (`src/partX_...`, `notebooks/partX_...`, `rendu_pdf/figures/partX_...`) et exporte ses scores dans `results/metrics/<methode>_<dataset>.json`.

---

## 📏 Rappel du Protocole d'Évaluation Standardisé

Chaque méthode est évaluée selon deux axes complémentaires :
- **Évaluation *a priori* (Data level)** : erreur calculée **uniquement sur les entrées manquantes** ($\text{MSE}/\text{MAE}$ sur $\log_{10} P(k)$ en fonction de $k$ ; erreur pixel + grilles comparatives `clean / corrupted / reconstructed` sur BloodMNIST).
- **Évaluation *a posteriori* (Task level)** : ajout des lignes **D** (*train on clean, test on reconstructed*) et **E** (*train on reconstructed, test on reconstructed*) à la table de référence **A / B / C**, et calcul de la fraction de performance propre récupérée :

$$\text{Fraction récupérée} = \frac{\text{score}_D - \text{score}_B}{\text{score}_A - \text{score}_B} \quad \text{(idem pour } E\text{)}$$

---

## 📄 Rendu Final

- **Rapport PDF final** : [`rendu_pdf/Rapport_Track1_Maxime_Paul_Aurelien.pdf`](./rendu_pdf/)
- **Support de soutenance (3 parties)** : [`rendu_pdf/Slides_Soutenance_Maxime_Paul_Aurelien.pdf`](./rendu_pdf/)
