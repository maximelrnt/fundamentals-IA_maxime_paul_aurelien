# 🗺️ Plan d'Action & Répartition (3 Parties + Soutenance Orale)

**Projet :** Track 1 — *Reconstructing Corrupted Data with Generative Models*  
**Cours :** Introduction to Generative AI  
**Équipe :** Maxime, Paul, Aurélien  
**Dépôt :** [maximelrnt/fundamentals-IA_maxime_paul_aurelien](https://github.com/maximelrnt/fundamentals-IA_maxime_paul_aurelien/)

---

## 1. Synthèse des Modalités & Règles Strictes du Sujet

### ⚠️ Règle d'Or (Éliminatoire en cas de non-respect)
> **Les modèles de reconstruction (baselines ET modèles génératifs VAE, GAN, Diffusion) doivent être entraînés EXCLUSIVEMENT sur les données corrompues.**  
> Les fichiers `quijote_pk_clean.npz` et `bloodmnist_{64,128}.npz` servent **uniquement à l'évaluation** (configurations de référence A/B/D et calcul d'erreur *a priori*).

### 📊 Les deux jeux de données
1. **Tabulaire — Cosmologie (`Quijote P(k)`)** :
   - $2\,000$ simulations N-corps, $500$ bins en $k \in [0.0089, 3.15]\,h/\text{Mpc}$, cibles = $5$ paramètres ($\Omega_m, \Omega_b, h, n_s, \sigma_8$).
   - **Corruption** : $350$ à $400$ bins supprimés aléatoirement par spectre ($\approx 75\%$ de `NaN`, seulement $100$–$150$ observés).
   - **Split obligatoire** : `1 600` train / `200` val / `200` test (**même seed = `42` partagée par tout le groupe**).
2. **Images — Médical (`BloodMNIST` $64\times64$)** :
   - $17\,092$ images RGB microscopiques ($8$ classes), splits officiels déjà fournis : `11 959` train / `1 712` val / `3 421` test.
   - **Corruption** ($\approx 50\%$ de pixels manquants en moyenne, mis à `0` sur les 3 canaux + masque booléen `s_mask == True`) :
     - Un bloc carré central décalé aléatoirement couvrant une fraction $b \sim \mathcal{U}(0.23, 0.27)$.
     - Des pixels aléatoires hors bloc couvrant une fraction $p \sim \mathcal{U}(0.23, 0.27)$.

### 🧠 Modèles Avals Imposés (Architecture & Hyperparamètres Figés)
Pour que seules les données changent d'une expérience à l'autre, tout le groupe utilise **exactement** les mêmes modèles avals :
- **MLP sur $P(k)$ (Régression $\to 5$ paramètres)** :
  - Entrée : $\log_{10} P(k)$ standardisé par bin (selon moyenne/écart-type du train clean pour Config A/B/D, ou du train considéré selon protocole unifié), bins manquants mis à `0` après standardisation ; cibles standardisées.
  - Architecture : `500 -> 256 -> 128 -> 5` avec activations `ReLU`.
  - Entraînement : Loss `MSE`, `Adam(lr=1e-3)`, `batch_size=64`, `300 epochs`, sélection de la meilleure époque sur `val`.
  - Métrique : **$R^2$ par paramètre** (et moyenne des 5 $R^2$).
- **CNN sur `BloodMNIST` $64\times64$ (Classification $\to 8$ classes)** :
  - Entrée : pixels ramenés dans `[0, 1]`.
  - Architecture : 3 blocs `[Conv2d(3x3, padding=1) -> ReLU -> MaxPool2d(2)]` avec `32, 64, 128` canaux, puis `Linear(128 * 8 * 8 -> 8)`.
  - Entraînement : Loss `CrossEntropy`, `Adam(lr=1e-3)`, `batch_size=128`, `15 epochs`, sélection de la meilleure époque sur `val`.
  - Métriques : **Accuracy** et **Macro-F1**.

### 🧪 Grille Complète d'Expériences (Configs A à E)
| Config | Entraînement Aval (MLP / CNN) | Test Aval (MLP / CNN) | Objectif |
| :---: | :--- | :--- | :--- |
| **A** | Clean | Clean | Plafond de performance (*Oracle*) |
| **B** | Clean | Corrupted | Dégradation brute sans reconstruction |
| **C** | Corrupted | Corrupted | Adaptation directe du modèle aval au masque |
| **D** | Clean | **Reconstructed** | Gain de reconstruction sans ré-entraîner l'aval |
| **E** | **Reconstructed** | **Reconstructed** | Pipeline complet sur données reconstruites |

**Indicateur clé exigé :** Taux de performance propre récupérée :
$$\text{Recovery}_D = \frac{\text{score}_D - \text{score}_B}{\text{score}_A - \text{score}_B} \quad \text{et} \quad \text{Recovery}_E = \frac{\text{score}_E - \text{score}_B}{\text{score}_A - \text{score}_B}$$

---

## 2. Découpage en 3 Parties Équilibrées (Option 1 — Par Famille Générative)

Pour travailler à 3 en Pull Requests **sans conflits Git** et avoir **3 parties d'oral autonomes et cohérentes**, on isole un socle commun minimal (`src/common/`) au Jour 1, puis chacun possède son propre module Python et ses notebooks.

---

### 👤 PARTIE 1 — Maxime : Socle Aval (A/B/C), Baselines & Modèle VAE
**Dossiers dédiés :** `src/common/`, `src/part1_maxime_baselines_vae/`, `notebooks/part1_maxime/`  
**Branche principale de travail :** `feat/maxime-socle-baselines-vae` (découpable en sous-PRs)

#### Tâches techniques :
1. **Socle commun (`src/common/`) — Jalon J1 pour débloquer Paul & Aurélien** :
   - `datasets.py` : Chargement des `.npz`, création et sauvegarde des indices de split `1600/200/200` (`seed=42`) pour Quijote, normalisation log10/standardisation sans fuite de données.
   - `downstream.py` : Implémentation stricte du **MLP** et du **CNN** imposés par l'énoncé + génération de la **Table de référence (Configs A, B, C)**.
   - `evaluation.py` : Fonctions standardisées d'évaluation *a priori* (erreur sur $\log_{10} P(k)$ en fonction de $k$ sur bins manquants uniquement ; MSE/MAE/PSNR sur pixels masqués + grilles visuelles `clean / corrupted / reconstructed`) et *a posteriori* (Configs **D** et **E** + calcul du Recovery score exporté en `.json`).
2. **Baselines d'imputation (`src/part1_maxime_baselines_vae/baselines.py`)** :
   - *Tabulaire $P(k)$* : Imputation par la moyenne (par bin sur les valeurs observées du train), KNN Imputation (`KNNImputer`), Interpolation 1D le long de $k$ (linéaire / cubique en échelle $\log k - \log P(k)$).
   - *Images BloodMNIST* : Remplissage par valeur moyenne, Inpainting classique OpenCV (`cv2.inpaint` Telea & Navier-Stokes).
3. **Reconstruction Générative par VAE sur données corrompues (`vae.py`)** :
   - Justification mathématique & implémentation d'un **Masked VAE / Partial VAE** (encodeur prenant `[x_obs, mask]`, ELBO calculée uniquement sur les entrées observées $\mathcal{L}_{\text{rec}} = \| (1 - M) \odot (x - \hat{x}) \|^2 + \beta D_{\text{KL}}$, et reconstruction par remplacement $x_{\text{rec}} = (1 - M) \odot x_{\text{obs}} + M \odot \hat{x}$).
   - Déclinaison MLP-VAE / Conv1D-VAE pour $P(k)$ et Conv2D-VAE pour `BloodMNIST` $64\times64$.
   - Évaluation complète *a priori* et *a posteriori* (Configs D & E) des baselines et des VAE.

---

### 👤 PARTIE 2 — Paul : Modèles GAN Entraînés sur Données Corrompues
**Dossiers dédiés :** `src/part2_paul_gan/`, `notebooks/part2_paul/`  
**Branche principale de travail :** `feat/paul-gan-reconstruction`

#### Tâches techniques :
1. **Conception théorique & Justification (entraînement sans données clean)** :
   - Problème clé : un discriminateur classique rejetterait les vraies données car elles contiennent des trous (`NaN` / `0`), ou forcerait le générateur à générer des trous !
   - Approche recommandée (**AmbientGAN / MisGAN**) :
     - Le Générateur $G(z)$ (ou conditionnel $G(x_{\text{obs}}, M, z)$ de type U-Net / ResNet avec bruit latent) produit un échantillon **complet** $\hat{x}$.
     - Avant de passer au Discriminateur $D$, on applique un **opérateur de corruption simulé** $\tilde{M}$ tiré selon la même loi que le dataset (masque aléatoire de 350–400 bins pour $P(k)$ ; bloc central $b\in[0.23,0.27]$ + pixels $p\in[0.23,0.27]$ ou tirage d'un masque réel indépendant de la banque de masques du train set).
     - Le Discriminateur compare donc des vrais échantillons corrompus $(1 - M) \odot x$ à des faux échantillons corrompus $(1 - \tilde{M}) \odot \hat{x}$, complété par une loss de cohérence $\| (1 - M) \odot (x - \hat{x}) \|_1$ sur les régions observées lors de l'inpainting.
2. **Implémentation sur les deux modalités** :
   - `gan_tabular.py` : Architecture 1D / ResMLP (avec WGAN-GP ou SpectralNorm pour stabiliser l'entraînement) sur $\log_{10} P(k)$.
   - `gan_images.py` : Architecture DCGAN / U-Net PatchGAN sur `BloodMNIST` $64\times64$.
3. ** Inférence, Reconstruction & Évaluation** :
   - Reconstruction des splits `train`, `val`, `test` en gardant les valeurs observées intactes et en injectant les prédictions de $G$ sur le masque $M$.
   - Appel des routines de `src/common/evaluation.py` pour produire les courbes d'erreur en fonction de $k$, les grilles visuelles BloodMNIST, et les scores avals **D** et **E** + Recovery.
   - Analyse spécifique GAN : netteté des textures vs hallucinations plausibles mais fausses (*mode collapse*, biais haute fréquence).

---

### 👤 PARTIE 3 — Aurélien : Modèles de Diffusion sur Données Corrompues & Synthèse Comparative
**Dossiers dédiés :** `src/part3_aurelien_diffusion/`, `notebooks/part3_aurelien/`  
**Branche principale de travail :** `feat/aurelien-diffusion-synthese`

#### Tâches techniques :
1. **Conception théorique & Justification (Diffusion sans données clean)** :
   - Adaptation du DDPM à l'observation partielle (type **Ambient Diffusion / Masked Score Matching**) :
     - Bruitage progressif $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon$ sur les coordonnées observées, et calcul de la loss de débruitage **uniquement sur les entrées non masquées** $(1 - M)$ (avec conditionnement du réseau $\epsilon_\theta(x_t, t, x_{\text{obs}}, M)$ ou masquage supplémentaire d'une sous-partie des bins observés façon *self-supervised masking* pour forcer l'interpolation inter-échelles).
     - **Échantillonnage d'inpainting (type RePaint / remplacement guidé)** : à chaque pas inverse $t \to t-1$, les régions connues $(1 - M)$ sont synchronisées avec la version bruitée de l'observation réelle $q(x_{t-1} \mid x_{\text{obs}})$, tandis que les régions manquantes $M$ sont générées par le débruiteur.
2. **Implémentation sur les deux modalités** :
   - `diffusion_tabular.py` : Réseau 1D U-Net / MLP à embeddings sinusoïdaux de temps $t$ et de nombre d'onde $k$ pour $P(k)$.
   - `diffusion_images.py` : U-Net 2D léger avec ResBlocks + Time Embedding + Attention $8\times8$/$16\times16$ sur `BloodMNIST` $64\times64$ (DDIM 50 steps pour accélérer la reconstruction des 17k images pour la Config E !).
3. **Synthèse Comparative Globale & Réponses aux 5 Questions Clés (`notebooks/part3_aurelien/synthese_finale.ipynb`)** :
   - Agrégation automatique des `.json` produits par Maxime (Baselines + VAE), Paul (GAN) et Aurélien (Diffusion).
   - Tableaux récapitulatifs finaux (Configs A, B, C, D, E + Recovery %) et graphiques comparatifs multi-modèles.
   - Analyse approfondie des **5 questions clés du sujet** :
     1. Accord ou divergence entre performance *data level* (MSE/PSNR) et *task level* ($R^2$, Macro-F1) ?
     2. Les modèles génératifs battent-ils les baselines simples, et sur quel type de données ? (Ex. l'interpolation $\log-\log$ sur $P(k)$ lisse vs l'échec des baselines sur le bloc central de BloodMNIST).
     3. La reconstruction est-elle plus utile en tabulaire ou en image, et pourquoi ?
     4. Quels paramètres cosmologiques ($\Omega_m, \sigma_8$ vs $\Omega_b, h, n_s$) sont récupérés ou perdus selon les échelles $k$ ?
     5. Quels sont les **risques des données reconstruites** (valeurs physiquement ou médicalement plausibles mais erronées — faux diagnostic cellulaire ou biais sur les barres d'erreur cosmologiques) ?

---

## 3. Chronogramme d'Exécution & Synchronisation PR

```mermaid
flowchart TD
    J1["Jalon 1 : Socle Commun (Maxime)\nsrc/common/ : splits, MLP, CNN, Configs A/B/C, eval D/E"] --> PR1["Merge PR #1 sur main"]
    PR1 --> M["Branche Maxime\nBaselines + Masked VAE\n(P(k) & BloodMNIST)"]
    PR1 --> P["Branche Paul\nAmbientGAN / MisGAN\n(P(k) & BloodMNIST)"]
    PR1 --> A["Branche Aurélien\nMasked Diffusion + DDIM\n(P(k) & BloodMNIST)"]
    M --> J2["Jalon 2 : Export JSON des métriques D/E + Figures"]
    P --> J2
    A --> J2
    J2 --> S["Jalon 3 : Synthèse croisée (Aurélien) & Rédaction PDF à 3\nrendu_pdf/Rapport_Track1_Maxime_Paul_Aurelien.pdf"]
    S --> O["Jalon 4 : Soutenance Orale en 3 Parties Égales"]
```

### Contrat d'Interface Technique (Zéro friction entre les 3 membres)
Chaque méthode de reconstruction exporte un dictionnaire standardisé (ou appelle directement `evaluate_reconstruction(...)` de `src/common/evaluation.py`) :
- **Pour Quijote $P(k)$** : `Pk_rec` de forme `(2000, 500)` en échelle originale $P(k)$ (sans aucun `NaN`, valeurs observées conservées à l'identique).
- **Pour BloodMNIST $64\times64$** : `train_rec`, `val_rec`, `test_rec` de forme `(N, 64, 64, 3)` en `float32` `[0, 1]` ou `uint8` `[0, 255]` (pixels observés conservés à l'identique).
- **Sortie JSON versionnée** : `results/metrics/<methode>_<dataset>.json` contenant erreurs *a priori*, scores `D`, scores `E`, et `recovery_D` / `recovery_E`.

---

## 4. Organisation de l'Oral en 3 Parties Équilibrées

Chaque membre dispose d'**exactement un tiers du temps de parole** avec un fil conducteur logique du problème vers la prise de recul critique :

### 🎤 Partie Orale 1 — Maxime (1/3 du temps) : *Problématique, Protocole Aval, Baselines & Approche Probabiliste (VAE)*
1. **Introduction & Enjeu** : Pourquoi les modèles classiques s'effondrent sur données incomplètes ($75\%$ manquants en cosmologie Quijote, $50\%$ bloc + bruit sur cellules sanguines BloodMNIST) et contrainte d'apprentissage **sans données propres**.
2. **Protocole expérimental rigoureux** : Modèles avals figés (MLP & CNN) et **Table de référence A / B / C** (chute brutale entre A et B, limites de C).
3. **Baselines classiques** : Pourquoi l'interpolation $\log-\log$ est redoutable sur $P(k)$ (spectre physique lisse) alors que `cv2.inpaint` floute le noyau cellulaire sur BloodMNIST.
4. **Modèle Génératif 1 — Masked VAE** : Formulation de l'ELBO masquée, résultats *a priori* et *a posteriori* (Configs D/E), compromis régularisation latente vs lissage excessif.

### 🎤 Partie Orale 2 — Paul (1/3 du temps) : *Apprentissage Adversarial sans Vérité Terrain Propre (GAN)*
1. **Le défi théorique du GAN masqué** : Pourquoi un GAN naïf échoue sur données trouées et comment l'architecture **AmbientGAN / MisGAN** contourne l'absence d'images propres en corrompant la sortie du générateur avant le discriminateur.
2. **Architectures & Stabilité d'entraînement** : Choix techniques sur $P(k)$ (1D) et BloodMNIST (2D), gestion de la cohérence aux bords du masque central.
3. **Résultats qualitatifs & quantitatifs** : Grilles visuelles (retour de textures cellulaires nettes vs flou du VAE/OpenCV), erreur en fonction de l'échelle $k$, performances D & E.
4. **Transition critique** : Phénomènes d'instabilité ou d'hallucinations réalistes motivant le passage aux modèles de diffusion.

### 🎤 Partie Orale 3 — Aurélien (1/3 du temps) : *Modèles de Diffusion Masqués, Synthèse Globale & Risques Métier*
1. **Modèle Génératif 3 — Masked Diffusion & Inpainting guidé** : Entraînement du débruiteur sur support partiel et échantillonnage conditionnel itératif (synchronisation des zones connues à chaque pas $t$, accélération DDIM).
2. **Benchmark Global A → E (Baselines vs VAE vs GAN vs Diffusion)** :
   - Comparaison *data level* vs *task level* (quand une belle image ou une faible MSE n'améliore pas forcément le classifieur/régresseur et inversement).
   - Différence fondamentale **Tabulaire physique ($P(k)$) vs Imagerie médicale (BloodMNIST)**.
3. **Interprétation scientifique & Risques critiques** :
   - Récupération différenciée des 5 paramètres cosmologiques ($\Omega_m, \sigma_8$ bien captés aux grandes/moyennes échelles vs dégénérescences sur $\Omega_b, h, n_s$).
   - **Dangers des reconstructions génératives** : hallucinations « plausibles mais fausses » (artefacts morphologiques sur un leucocyte faussant un diagnostic, ou sur-confiance statistique biaisant l'inférence cosmologique) et bonnes pratiques recommandées.
