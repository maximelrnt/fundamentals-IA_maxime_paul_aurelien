# 🎤 Script & Guide de Présentation Orale — Partie 1 (Maxime)

**Rôle :** Introduction, Socle Aval (Configs A/B/C), Baselines d'imputation & **Masked VAE (1D & 2D)**  
**Support :** [`notebooks/part1_maxime/part1_presentation_maxime.ipynb`](../../notebooks/part1_maxime/part1_presentation_maxime.ipynb)  
**Temps cible :** 1/3 du temps total de soutenance (ex. **5 à 6 minutes** sur un oral de 15–18 min)

---

## 🧭 Plan chronologique à suivre en montrant le notebook

### 1. Accroche & Problématique (~45 s) — *Cellules 1 à 2 du notebook*
> **Ce que tu montres à l'écran :** Les graphiques côte à côte d'un spectre $P(k)$ clean vs corrompu ($\approx 75\%$ de `NaN`) et d'une cellule sanguine `BloodMNIST` clean vs corrompue ($\approx 50\%$ masqués : bloc central + bruit).

**Ce que tu dis :**
- « En conditions réelles — capteurs défaillants, occlusion ou données manquantes — un modèle prédictif entraîné sur des données propres s'effondre. Notre objectif sur ce Track 1 est de **reconstruire les données manquantes** sur deux modalités radicalement opposées :
  1. **Tabulaire physique (`Quijote P(k)`)** : $2\,000$ spectres cosmologiques sur $500$ bins en $k$, avec **75 % de valeurs manquantes**, pour prédire $5$ paramètres cosmologiques ($\Omega_m, \Omega_b, h, n_s, \sigma_8$).
  2. **Imagerie médicale (`BloodMNIST` $64\times64$)** : $17\,092$ images RGB de cellules sanguines ($8$ classes), avec **50 % de pixels manquants** dont un gros **bloc central** qui masque souvent le noyau de la cellule.
- **Contrainte fondamentale que nous avons verrouillée dès le départ :** tous nos modèles de reconstruction (baselines, VAE, GAN et Diffusion) sont entraînés **exclusivement sur les données corrompues**. Les données *clean* ne servent jamais à l'entraînement, uniquement à l'évaluation — nous avons même mis en place un audit automatique GitHub Actions sur chaque Pull Request pour garantir zéro *data leakage*. »

---

### 2. Socle Aval Figé & Table de Référence A / B / C (~1 min) — *Cellule 3 du notebook*
> **Ce que tu montres à l'écran :** Le tableau des configurations **A, B, C** généré par `src/common/downstream.py` (MLP `500→256→128→5` pour $P(k)$ et CNN 3 blocs `32/64/128` pour BloodMNIST).

**Ce que tu dis :**
- « Pour comparer équitablement toutes les méthodes de notre équipe, j'ai d'abord figé un **socle commun** (`src/common/`) avec exactement les deux modèles avals imposés (MLP sur $\log_{10} P(k)$ standardisé évalué en $R^2$ par paramètre, et CNN sur BloodMNIST évalué en Accuracy et Macro-F1) et un split partagé (`seed=42`).
- Voici nos 3 points de repère :
  - **Config A (clean → clean)** : c'est notre **plafond** (*oracle*).
  - **Config B (clean → corrupted)** : on observe la **chute brutale** quand on teste un modèle propre sur des données trouées.
  - **Config C (corrupted → corrupted)** : ré-entraîner le modèle aval directement sur les données corrompues aide déjà beaucoup, mais reste en dessous de A.
- À partir de là, chaque reconstruction sera évaluée sur deux niveaux : **a priori** (erreur uniquement sur les zones manquantes `mask == True`) et **a posteriori** via les configs **D** (*clean → reconstructed*) et **E** (*reconstructed → reconstructed*), résumées par la **fraction de performance propre récupérée** $\frac{\text{score}_D - \text{score}_B}{\text{score}_A - \text{score}_B}$. »

---

### 3. Baselines Classiques : Pourquoi le Tabulaire et l'Image réagissent à l'opposé (~1 min 30) — *Cellule 4 du notebook*
> **Ce que tu montres à l'écran :** La courbe d'erreur MAE en fonction de $k$ pour Mean / KNN / Interpolation $\log-\log$, puis la grille visuelle `Clean / Corrupted / Mean / OpenCV Inpaint` sur BloodMNIST.

**Ce que tu dis :**
- « Avant d'utiliser des modèles génératifs, nous avons testé des baselines simples, toutes calibrées sans données propres :
  - **Sur $P(k)$ (Cosmologie)** : l'imputation par la moyenne échoue car elle ignore la forme propre à chaque simulation, le KNN fait mieux en exploitant des simulations voisines, mais **l'interpolation 1D en échelle $\log-\log$** est redoutablement efficace ! Pourquoi ? Parce que $P(k)$ est une courbe physique très lisse : même avec 75 % de trous aléatoires, il reste 100 à 150 points répartis sur le spectre, ce qui suffit localement pour reconstruire la courbe avec une erreur très faible (sauf parfois aux extrémités en $k$).
  - **Sur BloodMNIST (Images)** : c'est l'exact inverse. Remplir par la moyenne RGB crée un carré uniforme au milieu de la cellule, et **OpenCV `inpaint` (Telea)** propage les bords vers l'intérieur — ce qui marche bien sur les pixels isolés, mais **efface ou floute complètement le noyau cellulaire** sous le bloc central de 25 % ! C'est exactement là qu'on a besoin de modèles génératifs capables d'apprendre la structure globale des cellules. »

---

### 4. Modèle Génératif 1 : Masked VAE (1D & 2D) (~1 min 45) — *Cellules 5 à 6 du notebook*
> **Ce que tu montres à l'écran :** Le schéma/code de la loss `masked_vae_1d_loss` & `masked_vae_2d_loss`, les reconstructions du Masked VAE sur $P(k)$ et la grille visuelle sur BloodMNIST, puis le tableau comparatif A→E.

**Ce que tu dis :**
- « Pour entraîner un **VAE sans jamais voir de données propres**, nous avons conçu un **Masked VAE** (`MaskedVAE1D` et `MaskedConvVAE2D`) reposant sur 3 choix clés :
  1. **Conditionnement par le masque** : l'encodeur reçoit en entrée `[x_obs, obs_mask]` (donc $2\times500$ en 1D, et $4$ canaux `[R, G, B, mask]` en 2D) pour distinguer un vrai zéro d'une donnée manquante.
  2. **ELBO masquée** : la perte de reconstruction MSE est calculée **uniquement sur les entrées observées** (`obs_mask == 1`), avec un *beta-annealing* sur la divergence KL.
  3. **Masquage auto-supervisé supplémentaire** (`extra_drop_prob`) : pendant l'entraînement, on cache aléatoirement 10 à 15 % supplémentaires des pixels/bins observés à l'entrée de l'encodeur, tout en calculant la loss dessus. Cela force le VAE à généraliser hors du support vu, sans aucun *data leakage*.
  4. **À l'inférence**, on ne remplace que les zones manquantes : $x_{\text{rec}} = (1 - M) \odot x_{\text{obs}} + M \odot \hat{x}$.
- **Bilan du Masked VAE** : il apprend une représentation latente globale cohérente et surpasse nettement les baselines sur le bloc central de BloodMNIST en récupérant la forme globale de la cellule. En revanche, conformément à la théorie des VAE (perte MSE + prior gaussien), les reconstructions images restent **légèrement floues** sur les textures fines. »

---

### 5. Transition vers Paul (Partie 2 — GAN) (~15 s)
> **Ce que tu dis pour passer la parole :**
- « Pour dépasser cet effet de lissage propre au VAE et retrouver des textures cellulaires nettes sans jamais disposer d'images propres pour le discriminateur, je passe la parole à **Paul**, qui va présenter notre approche adversariale par **GAN entraîné sur données corrompues**. »

---

## 💡 Questions probables du jury sur ta partie (et réponses courtes)
- **Pourquoi standardiser $\log_{10} P(k)$ plutôt que $P(k)$ brut ?**  
  Parce que $P(k)$ s'étend sur plusieurs ordres de grandeur entre $k=0.0089$ et $k=3.15\,h/\text{Mpc}$ ; en espace linéaire, la MSE serait dominée à 99 % par les grands $P(k)$ (petits $k$) et ignorerait les petites échelles.
- **Pourquoi ajouter un `extra_drop_prob` dans le Masked VAE ?**  
  Sans masquage supplémentaire, l'encodeur pourrait apprendre une quasi-identité sur les entrées observées et mal extrapoler dans les zones jamais observées (comme le bloc central). Cacher 10–15 % des pixels observés crée une supervision gratuite 100 % issue des données corrompues.
- **Pourquoi l'interpolation $\log-\log$ est-elle si forte sur $P(k)$ ?**  
  Le spectre de puissance cosmologique est une fonction 1D très régulière ; un modèle génératif ne bat pas automatiquement une baseline physique exploitant la continuité en $k$, contrairement aux images 2D où un bloc central détruit l'information sémantique (noyau, granulations).
