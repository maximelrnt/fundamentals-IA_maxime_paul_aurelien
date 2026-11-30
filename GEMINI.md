# GEMINI.md — Contexte, Règles Strictes & Conventions pour Assistants IA

Ce fichier définit les instructions impératives pour tout agent IA (Gemini, Antigravity, etc.) intervenant sur le dépôt **`fundamentals-IA_maxime_paul_aurelien`** (*Track 1 : Reconstructing Corrupted Data with Generative Models*).

---

## 1. Règles Scientifiques Inviolables (HARD CONSTRAINTS)

### Règle n°1 : INTERDICTION ABSOLUE DE DATA LEAKAGE (Clean Data)
- **Tous les modèles de reconstruction (Baselines, VAE, GAN, Diffusion) ainsi que leurs normaliseurs d'entraînement doivent être entraînés EXCLUSIVEMENT sur les données corrompues** (`quijote_pk_corrupted.npz`, `bloodmnist_64_corrupted_b23-27c.npz`, `bloodmnist_128_corrupted_b23-27c.npz`).
- Les fichiers `quijote_pk_clean.npz` et `bloodmnist_{64,128}.npz` ne peuvent être chargés **QUE** dans les scripts d'évaluation (`src/common/downstream.py` pour les configs A, B, D et `src/common/evaluation.py` pour le calcul des erreurs *a priori* et grilles visuelles).
- **Ne jamais** utiliser les données clean pour calculer une loss d'entraînement d'un modèle génératif, sélectionner une époque d'un modèle génératif, ou ajuster un hyperparamètre d'imputation.

### Règle n°2 : Modèles Avals Strictement Figés
L'énoncé impose que **seules les données changent** entre les configurations A, B, C, D et E. Ne modifiez **jamais** les architectures ni les hyperparamètres suivants :

1. **MLP pour Quijote $P(k)$ (Régression vers 5 paramètres $\Omega_m, \Omega_b, h, n_s, \sigma_8$)** :
   - **Split** : `2000` simulations séparées en `1600` train / `200` val / `200` test (utiliser exactement la même permutation `seed=42` définie dans `src/common/`).
   - **Prétraitement d'entrée** : $\log_{10} P(k)$ standardisé par bin avec les statistiques du jeu d'entraînement clean (pour A, B, D ; pour C et E, documenter et appliquer de façon cohérente le protocole de `src/common/`), bins manquants mis à `0` **après** standardisation ; cibles `params` `(N, 5)` standardisées sur le train set.
   - **Architecture** : `Linear(500, 256) -> ReLU -> Linear(256, 128) -> ReLU -> Linear(128, 5)`.
   - **Optimisation** : Loss `MSELoss`, `Adam(lr=1e-3)`, `batch_size=64`, `300 epochs`, retenue du meilleur checkpoint sur la loss de `val`.
   - **Métrique** : Score $R^2$ par paramètre sur le split `test`.

2. **CNN pour BloodMNIST $64\times64$ (Classification 8 classes)** :
   - **Splits** : Splits officiels du fichier `.npz` (`11 959` train / `1 712` val / `3 421` test).
   - **Prétraitement d'entrée** : Pixels convertis en `float32` dans `[0, 1]` (format PyTorch `(N, 3, 64, 64)`).
   - **Architecture** : 3 blocs successifs `[Conv2d(in_c, out_c, kernel_size=3, padding=1) -> ReLU -> MaxPool2d(2)]` avec canaux `32, 64, 128` (la taille spatiale passe `64 -> 32 -> 16 -> 8`), suivis de `Flatten()` puis `Linear(128 * 8 * 8, 8)`.
   - **Optimisation** : Loss `CrossEntropyLoss`, `Adam(lr=1e-3)`, `batch_size=128`, `15 epochs`, retenue du meilleur checkpoint sur la loss/accuracy de `val`.
   - **Métriques** : `Accuracy` et `Macro-F1` sur le split `test`.

### Règle n°3 : Conservation des Entrées Observées à l'Inférence
Lorsqu'un modèle reconstruit un échantillon $x_{\text{obs}}$ affecté d'un masque de corruption $M$ (`True` / `1` = manquant, `False` / `0` = observé) :
- Ne remplacez **que** les valeurs manquantes :
  $$x_{\text{reconstructed}} = (1 - M) \odot x_{\text{obs}} + M \odot \hat{x}$$
- L'erreur *a priori* doit être calculée **uniquement sur les indices où $M = 1$** (manquants), jamais diluée sur tout le vecteur/toute l'image.

---

## 2. Organisation d'Équipe & Isolation des Fichiers (Workflow Pull Request)

Le projet est réparti entre **3 développeurs** qui travaillent en parallèle par Pull Requests :

- **Maxime (`part1_maxime_baselines_vae`)** : Propriétaire de `src/common/`, `src/part1_maxime_baselines_vae/`, `notebooks/part1_maxime/`, `rendu_pdf/figures/part1_baselines_vae/`.
- **Paul (`part2_paul_gan`)** : Propriétaire de `src/part2_paul_gan/`, `notebooks/part2_paul/`, `rendu_pdf/figures/part2_gan/`.
- **Aurélien (`part3_aurelien_diffusion`)** : Propriétaire de `src/part3_aurelien_diffusion/`, `notebooks/part3_aurelien/`, `rendu_pdf/figures/part3_diffusion_synthese/`.

### Consignes Git & Pull Requests pour l'Agent IA (Strictement Obligatoires) :
1. **Identification préalable de l'utilisateur** : demande ou déduis immédiatement si tu travailles pour **Maxime (Partie 1)**, **Paul (Partie 2)** ou **Aurélien (Partie 3)** et cantonne toutes tes créations/modifications à ses dossiers attitrés (voir `CONTRIBUTING.md`).
2. **INTERDICTION de commiter/pusher directement sur `main`** : crée systématiquement une branche dédiée (`feat/maxime-...`, `feat/paul-...`, `feat/aurelien-...`, `fix/...`, `docs/...`) depuis `origin/main` à jour, puis ouvre une Pull Request via `gh pr create` en remplissant intégralement `.github/pull_request_template.md`.
3. **Avant de toucher à un fichier partagé** (`src/common/*`, `README.md`, `requirements.txt`), vérifie explicitement avec l'utilisateur que ses deux coéquipiers sont prévenus afin d'éviter tout conflit de merge.
4. **Conformité CI GitHub Actions (`pr-checks.yml`)** :
   - Ne jamais versionner de données ou poids lourds (`*.npz`, `*.npy`, `*.pt`, `*.pth`, `*.ckpt`).
   - Ne jamais écrire le nom des fichiers `quijote_pk_clean.npz` ou `bloodmnist_{64,128}.npz` dans `src/part1_...`, `src/part2_...` ou `src/part3_...` (la CI bloquera la PR).
   - Ne jamais inclure de chemins absolus locaux (`C:\Users\...`, `/Users/...`, `/home/...`).
5. **Mode Audit / Code Review IA** : lorsqu'un membre demande à son IA de « relire le GitHub » ou « vérifier une PR », l'agent doit inspecter : (a) l'absence totale de fuite des données clean à l'entraînement ou dans la normalisation, (b) la fidélité exacte des architectures MLP et CNN de l'énoncé, (c) le calcul de l'erreur *a priori* restreint à `mask == True`, et (d) le respect des dossiers de chaque membre.
6. **Rendu PDF** : tout travail relatif au rapport final ou aux slides va dans `rendu_pdf/` (préférer un fichier `.tex` séparé par partie dans `rendu_pdf/src_rapport/`), avec cible finale `rendu_pdf/Rapport_Track1_Maxime_Paul_Aurelien.pdf`.
7. **Interdiction stricte des emojis** : n'utilise **aucun emoji quel qu'il soit** (ni dans le code, ni dans les commentaires/docstrings, ni dans les notebooks, ni dans les commits, ni dans les Pull Requests, ni dans la documentation ou tes réponses).

---

## 3. Contrat d'Interface Standard pour les Reconstructions

Pour permettre à la synthèse finale (Partie 3) d'agréger automatiquement toutes les expériences :

1. **Reconstructions Tabulaires $P(k)$** :
   - Tableau NumPy `float32` de shape `(2000, 500)` strictement positif (en espace $P(k)$ linéaire, compatible avec `np.log10`), aligné sur l'ordre original de `quijote_pk_corrupted.npz`, sans aucun `NaN`.
2. **Reconstructions Images BloodMNIST $64\times64$** :
   - Dictionnaire contenant `"train_images"`, `"val_images"`, `"test_images"` de shape `(N, 64, 64, 3)` en `uint8` `[0, 255]` (ou `float32` `[0, 1]` clairement typé et clippé).
   - Attention pour la **Config E** (*train on reconstructed, test on reconstructed*) : le modèle génératif doit pouvoir reconstruire **les 3 splits (`train`, `val`, `test`)** en un temps raisonnable (penser au batching GPU et à DDIM pour la Diffusion).
3. **Fichiers de métriques (`results/metrics/<nom_methode>.json`)** :
   ```json
   {
     "method": "masked_vae",
     "author": "Maxime",
     "dataset": "quijote_pk",
     "a_priori": {
       "mse_log10_missing": 0.0,
       "mae_log10_missing": 0.0
     },
     "a_posteriori": {
       "score_D": {},
       "score_E": {},
       "recovery_D": {},
       "recovery_E": {}
     }
   }
   ```

---

## 4. Bonnes Pratiques Techniques Python / PyTorch

- **Reproductibilité** : fixer systématiquement `SEED = 42` (`random`, `numpy`, `torch`, `torch.cuda.manual_seed_all`).
- **Compatibilité CPU / CUDA / Apple Silicon (MPS)** : toujours écrire du code agnostique au périphérique (`device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")`) car les 3 membres peuvent travailler sur Windows/Linux GPU ou Mac.
- **Chemins de fichiers** : utiliser `pathlib.Path` relatif à la racine du dépôt (`PROJECT_ROOT`), jamais de chemins absolus liés à une machine Windows personnelle (`C:\Users\...`).
- **Stabilité numérique sur $P(k)$** : travailler systématiquement sur $\log_{10} P(k)$ standardisé dans les réseaux de neurones (car $P(k)$ varie de plusieurs ordres de grandeur entre $k=0.0089$ et $k=3.15$), puis appliquer $10^{\hat{y}}$ pour revenir à $P(k)$.

- **Style rédactionnel** : aucun smiley ni emoji dans le dépôt (README, documentation, code, notebooks, commits et PR).
