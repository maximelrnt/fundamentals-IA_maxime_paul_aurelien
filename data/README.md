# 📁 Données du Projet (`data/`)

Placez ici les fichiers téléchargés depuis le dossier SharePoint du cours (**non versionnés sur Git** grâce au `.gitignore`) :

## 1. Tabulaire — Cosmologie (Quijote $P(k)$)
- `quijote_pk_corrupted.npz` — Spectres corrompus `(2000, 500)` avec `NaN`, `k` `(500,)`, `n_removed` `(2000,)`, `params` `(2000, 5)` ($\Omega_m, \Omega_b, h, n_s, \sigma_8$).
- `quijote_pk_clean.npz` — **ÉVALUATION UNIQUEMENT** (Configs A, B, D et métriques *a priori*). **Interdiction stricte d'entraînement dessus.**

## 2. Images — Médical (BloodMNIST)
- `bloodmnist_64_corrupted_b23-27c.npz` — Images RGB `(N, 64, 64, 3)` `uint8` (pixels manquants = `0`), masques booléens `s_mask` (`True` = manquant), labels `0-7`.
- `bloodmnist_64.npz` — **ÉVALUATION UNIQUEMENT** (Configs A, B, D et métriques *a priori*). **Interdiction stricte d'entraînement dessus.**
- *(Optionnel)* `bloodmnist_128_corrupted_b23-27c.npz` et `bloodmnist_128.npz`.

## Splits officiels à utiliser partout
- **Quijote $P(k)$** : `1600` train / `200` val / `200` test (indices fixés par seed partagée dans `src/common/`).
- **BloodMNIST** : splits officiels déjà présents dans les clés du `.npz` (`11 959` train / `1 712` val / `3 421` test).
