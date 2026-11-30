# Modèle de Pull Request — Fundamentals of GenAI (Track 1)

## 👤 Auteur & Partie concernée
- [ ] **Partie 1 (Maxime)** — Socle commun, Baselines & VAE
- [ ] **Partie 2 (Paul)** — GAN sur données corrompues (AmbientGAN / MisGAN)
- [ ] **Partie 3 (Aurélien)** — Diffusion sur données corrompues & Synthèse globale
- [ ] **Transverse / Rapport PDF (`rendu_pdf/`)**

## 🎯 Résumé des changements
<!-- Décrire brièvement ce qui a été ajouté ou modifié -->

## 🛡️ Checklist de conformité (OBLIGATOIRE avant merge)
- [ ] **Zéro Data Leakage** : Aucun modèle génératif ni baseline d'imputation n'a utilisé `quijote_pk_clean.npz` ou `bloodmnist_{64,128}.npz` pendant l'entraînement ou le tuning d'hyperparamètres.
- [ ] **Protocole aval respecté** : Les architectures et hyperparamètres du MLP ($P(k)$) et du CNN (BloodMNIST $64\times64$) n'ont pas été modifiés.
- [ ] **Format de sortie standardisé** : Les reconstructions exportées respectent le contrat d'interface (`src/common/`) pour permettre l'évaluation automatique (Configs D & E).
- [ ] **Pas de fichiers lourds versionnés** : Aucun fichier `.npz` de données ou `.pt` volumineux n'est inclus dans le commit.
- [ ] **Notebooks propres** : Code exécutable sans erreur de haut en bas, chemins relatifs uniquement.

## 📊 Résultats clés obtenus (si applicable)
<!-- Ex: R² moyen sur P(k), Accuracy / Macro-F1 sur BloodMNIST, MSE sur bins/pixels manquants -->
