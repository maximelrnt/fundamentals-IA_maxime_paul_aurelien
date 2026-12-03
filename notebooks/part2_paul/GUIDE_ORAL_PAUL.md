# Guide Complet & Script d'Oral — Partie 2 (Paul)

**Périmètre :** Reconstruction de données corrompues par **AmbientGAN / MisGAN** (1D sur Quijote $P(k)$ et 2D sur BloodMNIST $64\times64$)  
**Notebooks :** [`01_ambientgan_quijote_pk.ipynb`](./01_ambientgan_quijote_pk.ipynb) | [`02_ambientgan_bloodmnist_64.ipynb`](./02_ambientgan_bloodmnist_64.ipynb)  
**Temps cible à l'oral :** 5 à 6 minutes (1/3 de la soutenance)

---

## PARTIE A — Comprendre ta méthode en profondeur (avant l'oral)

### 1. Pourquoi un GAN classique échoue sur données corrompues ?
Un GAN oppose deux réseaux :
- Un **Générateur $G$** qui produit des données synthétiques $\hat{x}$.
- Un **Discriminateur $D$** qui doit distinguer les vraies données des fausses.

Ici, la règle absolue du projet interdit d'utiliser les données propres (`clean`) pendant l'entraînement. On n'a donc **que des données trouées** comme « vraies » données.
Si on entraîne un GAN classique dessus :
- $D$ voit des vraies données **avec des trous** et des sorties de $G$ **sans trous**.
- $D$ n'a même pas besoin d'analyser le contenu : il lui suffit de regarder s'il y a des trous pour avoir 100 % de réussite.
- En retour, $G$ apprendrait soit à **générer lui-même des trous**, soit ne recevrait aucun gradient utile pour reconstruire les zones manquantes.

### 2. L'idée clé d'AmbientGAN / MisGAN
Pour contourner l'absence de données propres, on **corrompt volontairement la sortie du générateur avant de la montrer au discriminateur** :
1. $G(x_{\text{obs}}, M, z)$ prend la donnée corrompue $x_{\text{obs}}$, son masque d'observation et un bruit latent $z$, puis génère une donnée **complète** $\hat{x}$.
2. On tire un **masque indépendant $\tilde{M}$** dans la banque de masques réels du jeu d'entraînement (`MaskBankSampler`).
3. On applique $\tilde{M}$ à $\hat{x}$ pour obtenir un faux échantillon corrompu $(1 - \tilde{M}) \odot \hat{x}$.
4. $D$ compare alors deux objets de même nature :
   - **Vrai corrompu** : $[(1 - M) \odot x,\; 1 - M]$
   - **Faux corrompu** : $[(1 - \tilde{M}) \odot \hat{x},\; 1 - \tilde{M}]$

**Pourquoi ça marche ?** Parce que si $\tilde{M}$ suit exactement la même loi que $M$, la seule façon pour $G$ de tromper $D$ sur n'importe quel masque $\tilde{M}$ est que sa sortie complète $\hat{x}$ soit réaliste **partout**, y compris dans les zones qui étaient masquées en entrée.

### 3. Pourquoi combiner plusieurs termes dans la perte du générateur ?
La perte adversariale seule peut rendre l'entraînement instable ou trop lent à converger dans les trous. On utilise donc une **perte hybride** :
- **Perte adversariale (Hinge Loss + Spectral Normalization sur $D$)** : pousse $G$ à produire des textures nettes et réalistes, tout en imposant une contrainte 1-Lipschitz sur $D$ pour stabiliser l'entraînement.
- **Cohérence L1 sur les entrées observées (`obs_L1`)** : oblige $G$ à rester fidèle aux valeurs réellement mesurées en entrée.
- **Auto-supervision L1 (`ss_L1`, `extra_hide_prob` = 10 à 15 %)** : pendant l'entraînement, on cache temporairement 10 à 15 % supplémentaires des pixels/bins qui étaient observés, et on calcule une erreur L1 dessus. Cela donne un signal direct d'inpainting **100 % issu des données corrompues (zéro data leakage)**.
- **Légère régularisation TV2 (en 1D uniquement)** : pénalise les variations brusques du 2e ordre le long de $k$ pour éviter des pics non physiques sur les spectres $P(k)$.

### 4. Les choix d'architecture sur les deux modalités
- **En 1D (Quijote $P(k)$, `gan_tabular.py`) :**
  - Les valeurs de $P(k)$ varient sur plusieurs ordres de grandeur : on travaille donc en **$\log_{10} P(k)$ standardisé par bin**, avec moyenne et écart-type calculés **uniquement sur les bins observés du train corrompu**.
  - Générateur **ResMLP** (4 blocs résiduels, `LayerNorm`, `SiLU`) + Discriminateur MLP avec **Spectral Normalization**.
- **En 2D (BloodMNIST $64\times64$, `gan_images.py`) :**
  - Générateur **U-Net 2D** prenant `[x_obs (3), obs_mask (1), z_map (4)]` avec `InstanceNorm` et des blocs **`Upsample(bilinear) + Conv2d`** au décodeur (évite les artefacts en damier typiques de `ConvTranspose2d`).
  - Discriminateur **PatchGAN 2D** (`SpectralNorm`) : au lieu d'un seul score global, il juge le réalisme local sur une grille de patchs $7\times7$, idéal pour les textures cellulaires.
  - Entraîné en précision mixte (**AMP CUDA**) pour tourner rapidement sur GPU et reconstruire les 3 splits (`train`, `val`, `test`) requis par la Config E.

### 5. Conservation exacte des données observées à l'inférence
Au moment de reconstruire une donnée finale, on ne garde la prédiction $\hat{x}$ **que sur les zones manquantes** :
$$x_{\text{rec}} = (1 - M) \odot x_{\text{obs}} + M \odot \hat{x}$$
Les bins observés de $P(k)$ et les pixels observés `uint8` de BloodMNIST sont conservés **à l'identique** (zéro dégradation sur ce qui était déjà connu).

---

## PARTIE B — Ce que tu dis à l'oral (5 à 6 minutes)

### 1. Transition depuis Maxime & Défi du GAN sans données propres (~1 min)
*À montrer : titre du notebook 1 ou schéma `G(x_obs, M, z) -> x_hat -> M_tilde -> D`.*

- « Maxime vient de montrer que le Masked VAE reconstruit bien la structure globale, mais que la perte MSE tend à lisser les textures fines sur les images. L'objectif de ma partie est d'utiliser un **GAN** pour retrouver des reconstructions plus nettes, tout en respectant strictement la contrainte de **zéro data leakage**.
- Le défi théorique est simple : nous n'avons aucune donnée propre pour le discriminateur. Si on lui montre des vraies données trouées face à des sorties complètes, il détecte juste les trous.
- J'ai donc implémenté une architecture de type **AmbientGAN / MisGAN** : le générateur produit un échantillon complet $\hat{x}$, mais avant de le passer au discriminateur, on lui applique un **masque indépendant $\tilde{M}$** tiré dans la banque de masques réels du train (`MaskBankSampler`). Le discriminateur compare ainsi uniquement des données corrompues entre elles, ce qui force le générateur à reconstruire de façon réaliste partout. »

---

### 2. AmbientGAN 1D — Quijote $P(k)$ (~1 min 30)
*À montrer : `01_ambientgan_quijote_pk.ipynb` (courbes `gan_pk_training_curves.png` + 3 spectres `gan_pk_examples.png`).*

- « En **1D sur Quijote $P(k)$** (75 % de bins manquants, entraîné uniquement sur les 1 600 spectres du train, `seed=42`), je normalise $\log_{10} P(k)$ par bin uniquement sur les valeurs observées du train.
- Le générateur est un **ResMLP conditionnel** et le discriminateur utilise la **Spectral Normalization** avec une **Hinge Loss**. Pour stabiliser l'apprentissage, je combine la perte adversariale avec une perte L1 sur les bins observés, une **L1 auto-supervisée** (en cachant temporairement 15 % de bins observés supplémentaires) et une légère régularisation TV2.
- Sur 200 epochs, l'entraînement converge proprement (`obs_L1` passe de `0.6089` à `0.0327`, `ss_L1` à `0.0339`), et à l'inférence on conserve exactement les bins observés.
- **Résultats officiels (split `seed=42` aligné sur `src/common/`, zéro data leakage)** :
  - *A priori* (bins manquants) : `RMSE = 0.0207`, `MAE = 0.0087` (meilleur que le Masked VAE 1D à `0.0210` / `0.0100`).
  - *A posteriori* : **Config D** `R² = 0.4586` (**77,5 %** de recovery, meilleur que toutes les baselines et le VAE à `76,7 %`), **Config E** `R² = 0.4796` (**78,9 %** de recovery), avec $\sigma_8$ récupéré à **99,3 %** (`R² = 0.992`) et $\Omega_m$ à `R² = 0.763`. »

---

### 3. AmbientGAN 2D — BloodMNIST $64\times64$ (~2 min)
*À montrer : `02_ambientgan_bloodmnist_64.ipynb` (courbes `gan_bloodmnist_training_curves.png` + grille `gan_bloodmnist_examples.png`).*

- « En **2D sur BloodMNIST $64\times64$** (50 % de pixels manquants dont un bloc central de ~25 % qui masque souvent le noyau de la cellule), j'ai conçu un **générateur U-Net 2D** couplé à un **discriminateur PatchGAN** avec Spectral Normalization.
- Deux choix techniques importants : des blocs `Upsample + Conv2d` au décodeur pour éviter les artefacts en damier, et un entraînement en précision mixte (AMP CUDA) sur les 11 959 images corrompues du train (40 epochs).
- Le modèle reconstruit ensuite les 3 splits (`train`, `val`, `test`) pour les évaluations aval D et E en préservant au bit près les pixels observés. Visuellement, sur la grille `Clean / Corrupted / AmbientGAN`, le GAN comble le bruit et le bloc central avec des contours cellulaires cohérents et des textures nettement plus franches qu'OpenCV ou le VAE.
- **Résultats officiels BloodMNIST 64×64** :
  - *A priori* (pixels masqués) : `PSNR = 17.24 dB`, `MAE = 0.0702` (un peu plus bas en pixel-wise que le VAE à `18.79 dB`, classique pour un GAN qui évite le lissage L2).
  - *A posteriori* : **Config D** `Accuracy = 49.61 %` (`Macro-F1 = 43.89 %`, `47,0 %` recovery), mais en **Config E** (CNN ré-entraîné sur reconstructions), l'AmbientGAN monte à **`Accuracy = 88.66 %` (`Macro-F1 = 87.28 %`, `93,6 %` de recovery)** — il bat nettement le Masked VAE (`86.20 %`) et la Config C (`83.75 %`, +4,9 pts), prouvant que la netteté des textures compte plus que le PSNR pixel pour le classifieur ! »

---

### 4. Regard critique & Transition vers Aurélien (~45 s)
*À montrer : la grille BloodMNIST reconstruite en pointant le bloc central.*

- « Cette approche adversariale a toutefois deux limites importantes :
  1. Le réglage entre le poids adversarial $\lambda_{\text{adv}}$ et les pertes L1 reste délicat.
  2. Surtout, un GAN privilégie la **vraisemblance visuelle locale** : quand le noyau d'une cellule est entièrement masqué, il peut halluciner un noyau très réaliste mais appartenant à une **autre classe cellulaire**, ce qui représente un vrai risque métier en imagerie médicale.
- Pour explorer une approche générative itérative plus stable que le jeu minimax des GANs, je passe maintenant la parole à **Aurélien** pour les **modèles de Diffusion masqués** et la synthèse comparative globale. »

---

## PARTIE C — Questions probables du jury (réponses courtes)

- **Pourquoi `MaskBankSampler` plutôt qu'un masque synthétique fixe ?**  
  En AmbientGAN / MisGAN, l'identifiabilité théorique exige que $\tilde{M}$ suive exactement la même loi que $M$. Tirer directement dans la banque de masques réels du train supprime tout biais entre $M$ et $\tilde{M}$.
- **Pourquoi ajouter une perte L1 auto-supervisée (`extra_hide_prob`) ?**  
  Sans elle, seul le discriminateur guide le générateur dans les trous. Cacher temporairement 10 à 15 % d'entrées observées donne une supervision L1 directe dans les zones masquées, 100 % issue des données corrompues (zéro data leakage).
- **Pourquoi `Upsample(bilinear) + Conv2d` au lieu de `ConvTranspose2d` ?**  
  Les convolutions transposées créent souvent des artefacts en damier (*checkerboard artifacts*), très visibles dans une grande zone d'inpainting.
- **Pourquoi SpectralNorm + Hinge Loss ?**  
  Ils imposent une contrainte 1-Lipschitz sur $D$ à faible coût, ce qui stabilise nettement l'entraînement par rapport à la BCE classique.
