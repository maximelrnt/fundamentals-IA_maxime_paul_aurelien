# 📄 Emplacement du Rendu PDF & Support de Soutenance (`rendu_pdf/`)

Ce dossier centralise le livrable écrit final du groupe (**Maxime, Paul, Aurélien**) ainsi que les ressources nécessaires à sa compilation et à la présentation orale.

## 📦 Structure du dossier

```text
rendu_pdf/
├── README.md                                          # Ce guide
├── Rapport_Track1_Maxime_Paul_Aurelien.pdf            # 🎯 Emplacement du PDF final à rendre
├── Slides_Soutenance_Maxime_Paul_Aurelien.pdf         # 🎯 Support de présentation orale (3 parties)
├── src_rapport/                                       # Sources du rapport (LaTeX ou Markdown)
│   └── main.tex                                       # Squelette pré-structuré en 3 parties
└── figures/                                           # Figures haute résolution exportées pour le PDF
    ├── part1_baselines_vae/                           # Courbes & grilles visuelles (Maxime)
    ├── part2_gan/                                     # Courbes & grilles visuelles (Paul)
    └── part3_diffusion_synthese/                      # Courbes & grilles comparatives (Aurélien)
```

## 📝 Convention de nommage et workflow PR pour le rendu

1. **Figures** : Chaque membre exporte ses graphiques finaux (`.png` 300 DPI ou `.pdf` vectoriel) dans son sous-dossier `rendu_pdf/figures/partX_.../` via sa Pull Request.
2. **Rédaction modulaire** :
   - **Maxime** rédige les sections *Introduction, Données, Modèles avals (A/B/C), Baselines et VAE*.
   - **Paul** rédige la section *Reconstruction par GAN sur données corrompues et analyse comparative*.
   - **Aurélien** rédige les sections *Reconstruction par Diffusion sur données corrompues, Synthèse globale (D/E), Réponses aux 5 questions clés et Risques*.
3. **Compilation finale** : Le PDF compilé est déposé à la racine de ce dossier sous le nom exact :
   `rendu_pdf/Rapport_Track1_Maxime_Paul_Aurelien.pdf` lors de la PR finale de release avant soumission.
