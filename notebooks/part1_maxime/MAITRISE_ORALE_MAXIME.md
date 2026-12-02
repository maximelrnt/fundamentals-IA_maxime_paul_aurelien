# Fiche de Maîtrise Orale — Partie 1 (Maxime)

Ce document te prépare à **maîtriser parfaitement ta prise de parole** (1/3 de la soutenance, ~5 à 6 minutes) et à **expliquer clairement chaque cellule du notebook final** (`notebooks/FINAL_Track1_Presentation_Complete.ipynb` et `notebooks/part1_maxime/part1_presentation_maxime.ipynb`).

---

## 1. Ton rôle dans l'architecture du projet (ce que tu dois revendiquer clairement)

Tu es le premier à parler. Tu poses les fondations scientifiques et techniques de tout le groupe :
1. **Tu as construit le socle commun (`src/common/`)** utilisé par Paul et Aurélien :
   - `datasets.py` : chargement des `.npz`, split fixe `1600 / 200 / 200` (`seed=42`) pour Quijote $P(k)$, standardisation $\log_{10} P(k)$, et conservation stricte des entrées observées (`enforce_observed_pk` / `enforce_observed_images`).
   - `downstream.py` : les deux modèles avals imposés par l'énoncé (**QuijoteMLP** et **BloodMNISTCNN**) et la table de référence **Configs A, B, C**.
   - `evaluation.py` : le protocole d'évaluation unifié (*a priori* uniquement sur `mask == True`, *a posteriori* **Configs D & E**, calcul du **Recovery %** et export JSON dans `results/metrics/`).
2. **Tu as implémenté et évalué toutes les baselines** (Mean, KNN, Interpolation $\log-\log$ linéaire et cubique sur $P(k)$ ; Mean RGB et OpenCV Telea sur BloodMNIST).
3. **Tu as conçu, entraîné et évalué le premier modèle génératif : Masked VAE (1D et 2D)**, entraîné **100 % sur données corrompues**.

---

## 2. Ce que fait le notebook final — Cellule par cellule (pour ta partie)

### Cellule 1 — Imports & Détection automatique (`PROJECT_ROOT`, `METRICS_DIR`, `FIGURES_DIR`)
- **Ce que fait le code** : charge le module commun `src.common` avec des chemins relatifs (`pathlib.Path`) et liste automatiquement tous les fichiers `.json` produits par les 3 membres dans `results/metrics/`.
- **Ce que tu dis** : « Notre notebook final agrège automatiquement les résultats JSON standardisés de nos 3 parties. Tout est reproductible avec la même graine (`seed=42`) et le même protocole aval. »

### Cellule 2 — Visualisation de la corruption (Quijote $P(k)$ & BloodMNIST $64\times64$)
- **Ce que fait le code** : affiche côte à côte un spectre cosmologique $P(k)$ en échelle $\log-\log$ (courbe clean en transparence vs ~25 % de points observés) et une image de cellule sanguine (clean, corrompue, et masque booléen blanc = manquant).
- **Ce que tu dis** :
  - « On s'attaque à deux modalités très différentes :
    1. **Cosmologie (`Quijote P(k)`)** : $2\,000$ spectres sur $500$ bins en $k$, avec **75 % de valeurs manquantes aléatoires (`NaN`)**. La tâche aval est une régression par MLP vers 5 paramètres cosmologiques ($\Omega_m, \Omega_b, h, n_s, \sigma_8$), évaluée en $R^2$.
    2. **Imagerie médicale (`BloodMNIST` $64\times64$)** : $17\,092$ cellules sanguines (8 classes) avec **50 % de pixels manquants**, combinant un **bloc central de ~25 %** (qui cache souvent le noyau de la cellule) et ~25 % de bruit aléatoire autour. La tâche aval est une classification par CNN, évaluée en Accuracy et Macro-F1. »
  - « **Règle d'or respectée partout :** aucun modèle de reconstruction ne voit jamais les données *clean* pendant son entraînement. Nous avons même mis un contrôle automatique GitHub Actions sur chaque Pull Request pour empêcher tout *data leakage*. »

### Cellule 3 — Figures Partie 1 (`quijote_mae_vs_k_part1.png`, grilles OpenCV & Masked VAE)
- **Ce que fait le code** : affiche ta courbe d'erreur MAE en fonction du nombre d'onde $k$ (calculée uniquement sur les bins manquants) et les grilles comparatives `Clean / Corrupted / Reconstructed` sur BloodMNIST.
- **Ce que tu expliques sur les Baselines** :
  - « Sur $P(k)$, la moyenne échoue car chaque simulation a sa propre amplitude. Le KNN fait beaucoup mieux, et **l'interpolation linéaire en $\log-\log$** est redoutable parce que $P(k)$ est une courbe physique très lisse : en Config E, elle récupère déjà **87.5 %** de la performance propre (`R² = 0.6083`). »
  - « Sur BloodMNIST, **OpenCV `inpaint` (Telea)** propage les couleurs depuis les bords : cela nettoie bien les pixels isolés, mais **lisse et efface la structure interne du noyau** sous le gros bloc central. »
- **Ce que tu expliques sur le Masked VAE (1D & 2D)** :
  - « Comment entraîner un VAE sans données propres ? Trois ingrédients :
    1. **Conditionnement par le masque** : on donne à l'encodeur `[x_obs, obs_mask]` (1000 entrées en 1D, 4 canaux `[R, G, B, mask]` en 2D) pour qu'il sache où sont les trous.
    2. **ELBO masquée** : la loss MSE n'est calculée **que sur les entrées observées** (`obs_mask == 1`), avec un *beta-annealing* sur la divergence KL.
    3. **Masquage auto-supervisé (`extra_drop_prob` = 10–15 %)** : on cache aléatoirement une petite fraction supplémentaire des entrées observées en entrée de l'encodeur tout en gardant la loss dessus, ce qui force le décodeur à généraliser dans les trous.
    4. À l'inférence, on conserve strictement les valeurs observées : $x_{\text{rec}} = (1 - M) \odot x_{\text{obs}} + M \odot \hat{x}$. »

### Cellules de Synthèse Globale — Les chiffres clés de TA partie à connaître par cœur

#### Quijote $P(k)$ (MLP figé, 300 epochs)
- **Config A** (*clean $\to$ clean*) : $R^2$ moyen = **0.7947** (plafond)
- **Config B** (*clean $\to$ corrupted*) : $R^2$ moyen = **-0.6965** (effondrement total)
- **Config C** (*corrupted $\to$ corrupted*) : $R^2$ moyen = **0.3596**
- **Ton Masked VAE 1D** : **meilleur RMSE *a priori* de la Partie 1 (`0.0210`)** et **meilleur score Config D de la Partie 1 (`R² = 0.4472`, soit `76.7 %` de recovery)** — il bat Mean, KNN et les interpolations en Config D ! En Config E, l'interpolation linéaire monte à `0.6083` (`87.5 %`) vs `0.5587` (`84.2 %`) pour le VAE.

#### BloodMNIST $64\times64$ (CNN figé, 15 epochs)
- **Config A** (*clean $\to$ clean*) : Accuracy = **93.98 %** | Macro-F1 = **93.68 %**
- **Config B** (*clean $\to$ corrupted*) : Accuracy = **10.26 %** | Macro-F1 = **5.74 %**
- **Config C** (*corrupted $\to$ corrupted*) : Accuracy = **83.75 %** | Macro-F1 = **81.26 %**
- **OpenCV Telea** : PSNR = **17.53 dB** | Acc D = **65.71 %** | Acc E = **89.62 %**
- **Ton Masked VAE 2D** : **meilleur PSNR *a priori* (`18.79 dB`)**, mais Acc D = **53.96 %** et Acc E = **86.20 %**.

---

## 3. Ta phrase de conclusion & transition vers Paul (Partie 2 — GAN)

> « Sur BloodMNIST, notre résultat le plus intéressant est ce paradoxe : le **Masked VAE 2D** obtient un meilleur PSNR *a priori* (`18.79 dB` vs `17.53 dB` pour OpenCV), mais une Accuracy aval inférieure en Config D (`53.96 %` vs `65.71 %`). Pourquoi ? Parce que la perte MSE du VAE produit des reconstructions globalement cohérentes mais **légèrement floues**, ce qui perturbe les filtres haute fréquence du CNN entraîné sur images nettes. Cela montre dès la Partie 1 que *niveau données* et *niveau tâche* ne coïncident pas toujours — et justifie de passer à une approche adversariale pour retrouver des textures nettes. Je passe la parole à **Paul** pour l'**AmbientGAN**. »

---

## 4. Questions pièges du jury & réponses rapides

1. **Pourquoi travailler en $\log_{10} P(k)$ dans le MLP et le VAE 1D ?**  
   Parce que $P(k)$ varie sur plusieurs ordres de grandeur entre $k=0.0089$ et $k=3.15\,h/\text{Mpc}$. Sans $\log_{10}$, la MSE serait écrasée par les grands $P(k)$ aux petites valeurs de $k$ et ignorerait les petites échelles.
2. **Pourquoi l'interpolation linéaire bat-elle le VAE 1D en Config E mais pas en Config D ?**  
   En Config D, le MLP clean est très sensible aux petits artefacts d'extrapolation aux bords en $k$ produits par l'interpolation, alors que le VAE produit des spectres globalement réguliers. En Config E, le MLP ré-entraîné apprend à corriger ces biais locaux de l'interpolation linéaire.
3. **Comment garantissez-vous qu'il n'y a pas de *data leakage* ?**  
   Toutes les statistiques de normalisation et tous les poids des baselines et du Masked VAE sont calculés exclusivement sur `quijote_pk_corrupted.npz` et `bloodmnist_64_corrupted_b23-27c.npz`. Un script CI (`.github/workflows/pr-checks.yml`) vérifie automatiquement qu'aucun module de `part1`, `part2` ou `part3` n'importe un fichier `clean`.
4. **Pourquoi la Config C (`corrupted -> corrupted`) atteint-elle déjà 83.75 % sur BloodMNIST ?**  
   Parce que 50 % des pixels restent visibles (dont le contour de la cellule et le fond) et le CNN entraîné sur données masquées apprend à ignorer les zéros du masque, contrairement au CNN de la Config B qui interprète les pixels noirs comme du signal réel (chute à 10.26 %).
