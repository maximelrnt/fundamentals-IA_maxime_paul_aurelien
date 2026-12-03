"""Générateur reproductible du rapport final PDF (Track 1 — Maxime, Paul, Aurélien).

Lit automatiquement les métriques JSON dans `results/metrics/` et les figures dans
`rendu_pdf/figures/` pour compiler `rendu_pdf/Rapport_Track1_Maxime_Paul_Aurelien.pdf`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "rendu_pdf" / "figures"
OUT_PDF = PROJECT_ROOT / "rendu_pdf" / "Rapport_Track1_Maxime_Paul_Aurelien.pdf"


def load_json(path: Path) -> Dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(val, digits: int = 4) -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f}"


def fmt_pct(val) -> str:
    if val is None:
        return "-"
    return f"{100.0 * val:.1f}%"


def add_figure(story: List, path: Path, caption: str, styles, max_width_cm: float = 16.0, max_height_cm: float = 7.5) -> None:
    if not path.exists():
        return
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        w_px, h_px = im.size
    ratio = h_px / float(w_px)
    w = max_width_cm * cm
    h = w * ratio
    if h > max_height_cm * cm:
        h = max_height_cm * cm
        w = h / ratio
    story.append(
        KeepTogether(
            [
                Spacer(1, 0.2 * cm),
                Image(str(path), width=w, height=h),
                Spacer(1, 0.1 * cm),
                Paragraph(caption, styles["Caption"]),
                Spacer(1, 0.35 * cm),
            ]
        )
    )


def build_styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=25,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#1B365D"),
            spaceAfter=10,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CoverSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=16,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#444444"),
            spaceAfter=16,
        )
    )
    styles.add(
        ParagraphStyle(
            name="H1",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=13.5,
            leading=17,
            textColor=colors.HexColor("#1B365D"),
            spaceBefore=12,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="H2",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#2C5282"),
            spaceBefore=8,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Body",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BulletItem",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13,
            leftIndent=14,
            firstLineIndent=-8,
            alignment=TA_JUSTIFY,
            spaceAfter=3.5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Caption",
            parent=styles["Italic"],
            fontName="Helvetica-Oblique",
            fontSize=8.3,
            leading=10.5,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#555555"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="Callout",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.2,
            leading=13,
            leftIndent=8,
            rightIndent=8,
            spaceBefore=6,
            spaceAfter=8,
            backColor=colors.HexColor("#EEF4FA"),
            borderColor=colors.HexColor("#1B365D"),
            borderWidth=0.6,
            borderPadding=6,
            textColor=colors.HexColor("#1B365D"),
        )
    )
    return styles


def make_table(data: List[List[str]], col_widths: List[float]) -> Table:
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F8FC")]),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E0")),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    return t


def add_page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(2.0 * cm, 1.2 * cm, "Track 1 — Reconstructing Corrupted Data with Generative Models (Maxime, Paul, Aurelien)")
    canvas.drawRightString(A4[0] - 2.0 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_report() -> None:
    styles = build_styles()
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
        title="Track 1 - Reconstructing Corrupted Data with Generative Models",
        author="Maxime Laurent, Paul, Aurelien",
    )

    story: List = []

    # --- En-tête / Couverture compacte ---
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("Project — Track 1 : Reconstructing Corrupted Data with Generative Models", styles["CoverTitle"]))
    story.append(
        Paragraph(
            "Introduction to Generative AI — Cosmologie (Quijote P(k)) &amp; Imagerie Médicale (BloodMNIST 64x64)<br/>"
            "<b>Équipe :</b> Maxime Laurent (Partie 1 : Socle, Baselines &amp; VAE) | "
            "Paul (Partie 2 : AmbientGAN) | Aurélien (Partie 3 : Diffusion &amp; Synthèse)<br/>"
            "<b>Dépôt GitHub :</b> github.com/maximelrnt/fundamentals-IA_maxime_paul_aurelien",
            styles["CoverSubtitle"],
        )
    )
    story.append(
        Paragraph(
            "Règle fondamentale respectée sur l'ensemble du projet (Zéro Data Leakage) : tous les modèles de "
            "reconstruction (Baselines, Masked VAE, AmbientGAN, Masked Diffusion) sont entraînés exclusivement sur "
            "les données corrompues. Les fichiers propres (quijote_pk_clean.npz et bloodmnist_64.npz) sont utilisés "
            "uniquement pour l'évaluation (configurations A, B, D et erreur a priori sur les zones manquantes). Un audit "
            "automatique GitHub Actions (.github/workflows/pr-checks.yml) vérifie cette règle sur chaque Pull Request.",
            styles["Callout"],
        )
    )

    # --- Section 1 : Problème, Données & Protocole Aval ---
    story.append(Paragraph("1. Problématique, Jeux de Données et Protocole Aval Figé", styles["H1"]))
    story.append(
        Paragraph(
            "En conditions réelles (capteurs défaillants, occlusions, mesures perdues), les modèles prédictifs "
            "entraînés sur données propres s'effondrent dès que les entrées sont incomplètes. Ce projet évalue la "
            "capacité des modèles génératifs (VAE, GAN, Diffusion) comparés à des baselines classiques à reconstruire "
            "les parties manquantes sur deux modalités contrastées :",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "- <b>Tabulaire — Cosmologie (Quijote P(k)) :</b> 2 000 spectres de puissance de la matière sur 500 bins "
            "k in [0.0089, 3.15] h/Mpc, associés à 5 paramètres cosmologiques (Om, Ob, h, ns, s8). Entre 350 et 400 bins "
            "sont supprimés aléatoirement par spectre (~75% de NaN). Split fixe partagé : 1 600 train / 200 val / 200 test (seed=42).",
            styles["BulletItem"],
        )
    )
    story.append(
        Paragraph(
            "- <b>Images — Imagerie Médicale (BloodMNIST 64x64) :</b> 17 092 images microscopiques RGB de cellules "
            "sanguines (8 classes, splits officiels 11 959 / 1 712 / 3 421). Environ 50% des pixels sont mis à 0 : "
            "un bloc carré central décalé aléatoirement (fraction b ~ U(0.23, 0.27)) + des pixels aléatoires hors bloc "
            "(fraction p ~ U(0.23, 0.27)), accompagnés d'un masque booléen.",
            styles["BulletItem"],
        )
    )
    story.append(
        Paragraph(
            "<b>Modèles avals strictement figés (src/common/downstream.py) :</b> pour que seules les données changent "
            "entre les expériences, tout le groupe utilise exactement les mêmes modèles avals : "
            "(1) <b>MLP Quijote</b> (500 -&gt; 256 -&gt; 128 -&gt; 5, ReLU, entrée log10 P(k) standardisé par bin avec "
            "manquants mis à 0, MSE, Adam 1e-3, batch 64, 300 epochs, best val epoch, métrique R2 par paramètre) ; "
            "(2) <b>CNN BloodMNIST</b> (3 blocs [Conv 3x3 -&gt; ReLU -&gt; MaxPool 2] de 32, 64, 128 canaux + Linear 8, "
            "Cross-Entropy, Adam 1e-3, batch 128, 15 epochs, best val epoch, métriques Accuracy et Macro-F1). "
            "Chaque reconstruction conserve strictement les entrées observées : x_rec = (1 - M) * x_obs + M * x_hat.",
            styles["Body"],
        )
    )

    # --- Section 2 : Choix d'Architectures (3 Parties) ---
    story.append(Paragraph("2. Méthodes de Reconstruction Entraînées sur Données Corrompues", styles["H1"]))

    story.append(Paragraph("2.1 Partie 1 (Maxime) — Baselines d'Imputation et Masked VAE (1D &amp; 2D)", styles["H2"]))
    story.append(
        Paragraph(
            "<b>Baselines :</b> sur P(k), imputation par la moyenne par bin en log10 P(k), KNNImputer (k=10, pondéré "
            "par la distance) et interpolation 1D le long de log10(k) (linéaire et cubique). Sur BloodMNIST, remplissage "
            "par la moyenne RGB des pixels observés du train et inpainting classique OpenCV (cv2.inpaint TELEA).<br/>"
            "<b>Masked VAE (vae_tabular.py &amp; vae_images.py) :</b> l'encodeur reçoit la concaténation de l'entrée "
            "observée et du masque [x_obs, obs_mask] (1000 dimensions en 1D ; 4 canaux [R, G, B, mask] en 2D). La perte "
            "ELBO calcule la MSE <i>exclusivement sur les entrées observées</i> (obs_mask = 1) avec warm-up KL. Un masquage "
            "auto-supervisé supplémentaire (extra_drop_prob = 10-15%) cache aléatoirement des entrées observées à l'entrée "
            "de l'encodeur tout en gardant la loss dessus, forçant le décodeur à généraliser dans les trous sans données clean.",
            styles["Body"],
        )
    )

    story.append(Paragraph("2.2 Partie 2 (Paul) — AmbientGAN / MisGAN (1D &amp; 2D)", styles["H2"]))
    story.append(
        Paragraph(
            "Un discriminateur classique ne peut pas comparer des échantillons générés complets à de vraies données "
            "corrompues sans inciter le générateur à reproduire les trous. L'approche <b>AmbientGAN / MisGAN</b> "
            "(src/part2_paul_gan/) contourne cet obstacle : le générateur G(x_obs, M, z) produit un échantillon complet, "
            "puis un opérateur de corruption aléatoire indépendant (tiré d'une banque de masques réels du train) est "
            "appliqué <i>avant</i> le discriminateur D. La loss combine Hinge adversarial loss, cohérence L1 sur les zones "
            "observées (lambda_obs=5.0) et perte auto-supervisée L1 (lambda_ss=10.0) : ResMLP 1D (200 epochs) sur P(k) "
            "et U-Net + PatchGAN 2D (40 epochs) sur BloodMNIST 64x64.",
            styles["Body"],
        )
    )

    story.append(Paragraph("2.3 Partie 3 (Aurélien) — Masked Diffusion &amp; DDIM RePaint (1D &amp; 2D)", styles["H2"]))
    story.append(
        Paragraph(
            "Les modèles de diffusion masqués (src/part3_aurelien_diffusion/) entraînent un débruiteur conditionné "
            "uniquement sur les coordonnées observées, en masquant aléatoirement une fraction des entrées observées au "
            "conditionnement (masquage auto-supervisé, validation par val_hidden_mse sans aucune donnée clean). "
            "À l'inférence, un échantillonnage inverse accéléré <b>DDIM + RePaint</b> (50 pas) resynchronise à chaque "
            "étape t les régions connues (1 - M) avec la version bruitée q(x_{t-1} | x_obs) tandis que les zones "
            "manquantes M sont générées de manière cohérente avec le contexte observé.",
            styles["Body"],
        )
    )

    # --- Section 3 : Résultats Quantitatifs (Tables A -> E) ---
    story.append(PageBreak())
    story.append(Paragraph("3. Résultats Quantitatifs Complets (Configurations A à E &amp; Recovery)", styles["H1"]))

    # Table 1: Quijote P(k)
    story.append(Paragraph("3.1 Dataset Tabulaire — Cosmologie Quijote P(k)", styles["H2"]))
    ref_pk = load_json(METRICS_DIR / "reference_abc_quijote_pk.json")
    pk_rows = [["Méthode", "Auteur", "RMSE log10", "MAE log10", "R2 D", "R2 E", "Rec D", "Rec E", "Om(D)", "Ob(D)", "s8(D)"]]
    if ref_pk:
        for cfg in ("A", "B", "C"):
            c = ref_pk["configs"][cfg]
            pk_rows.append([
                f"Ref Config {cfg}",
                "Commun",
                "-",
                "-",
                fmt(c["r2_mean"]),
                "-",
                "100.0%" if cfg == "A" else ("0.0%" if cfg == "B" else "-"),
                "-",
                fmt(c["r2_per_param"]["Om"], 3),
                fmt(c["r2_per_param"]["Ob"], 3),
                fmt(c["r2_per_param"]["s8"], 3),
            ])
    for p in sorted(METRICS_DIR.glob("*_quijote_pk.json")):
        if p.name.startswith("reference_abc"):
            continue
        rep = load_json(p)
        ap, post = rep["a_priori"], rep["a_posteriori"]
        r2d = post["score_D"]["r2_per_param"]
        pk_rows.append([
            rep["method"],
            rep.get("author", "-"),
            fmt(ap["rmse_log10_missing"]),
            fmt(ap["mae_log10_missing"]),
            fmt(post["score_D"]["r2_mean"]),
            fmt(post["score_E"]["r2_mean"]),
            fmt_pct(post["recovery_D"]["mean"]),
            fmt_pct(post["recovery_E"]["mean"]),
            fmt(r2d["Om"], 3),
            fmt(r2d["Ob"], 3),
            fmt(r2d["s8"], 3),
        ])

    story.append(make_table(pk_rows, [3.1*cm, 1.35*cm, 1.45*cm, 1.45*cm, 1.3*cm, 1.3*cm, 1.3*cm, 1.3*cm, 1.25*cm, 1.25*cm, 1.25*cm]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            "<b>Lecture Quijote P(k) :</b> sans reconstruction (Config B), le MLP clean s'effondre à R2 = -0.6965. "
            "La <b>Diffusion 1D (Aurélien)</b> obtient les meilleurs résultats à tous les niveaux : RMSE = 0.0111, "
            "R2_D = 0.6216 (88.4% de recovery) et R2_E = 0.6368 (89.4% de recovery). L'<b>AmbientGAN 1D (Paul)</b> "
            "se place juste derrière parmi les modèles génératifs en dépassant le <b>Masked VAE 1D (Maxime)</b> à la "
            "fois a priori (RMSE = 0.0207 vs 0.0210, MAE = 0.0087 vs 0.0100) et a posteriori (R2_D = 0.4586 / 77.5% "
            "de recovery, R2_E = 0.4796 / 78.9% de recovery, avec s8 récupéré à 99.3%), tandis que l'interpolation "
            "linéaire log-log reste très compétitive en Config E (87.5% de recovery).",
            styles["Body"],
        )
    )

    # Table 2: BloodMNIST 64x64
    story.append(Paragraph("3.2 Dataset Images — Imagerie Médicale BloodMNIST 64x64", styles["H2"]))
    ref_bm = load_json(METRICS_DIR / "reference_abc_bloodmnist_64.json")
    bm_rows = [["Méthode", "Auteur", "PSNR (dB)", "MAE", "Acc D", "F1 D", "Acc E", "F1 E", "Rec Acc D", "Rec Acc E"]]
    if ref_bm:
        for cfg in ("A", "B", "C"):
            c = ref_bm["configs"][cfg]
            bm_rows.append([
                f"Ref Config {cfg}",
                "Commun",
                "-",
                "-",
                fmt_pct(c["accuracy"]),
                fmt_pct(c["macro_f1"]),
                "-",
                "-",
                "100.0%" if cfg == "A" else ("0.0%" if cfg == "B" else "-"),
                "-",
            ])
    for p in sorted(METRICS_DIR.glob("*_bloodmnist_64.json")):
        if p.name.startswith("reference_abc"):
            continue
        rep = load_json(p)
        ap, post = rep["a_priori"], rep["a_posteriori"]
        bm_rows.append([
            rep["method"],
            rep.get("author", "-"),
            fmt(ap["psnr_missing_db"], 2),
            fmt(ap["mae_missing"], 4),
            fmt_pct(post["score_D"]["accuracy"]),
            fmt_pct(post["score_D"]["macro_f1"]),
            fmt_pct(post["score_E"]["accuracy"]),
            fmt_pct(post["score_E"]["macro_f1"]),
            fmt_pct(post["recovery_D"]["accuracy"]),
            fmt_pct(post["recovery_E"]["accuracy"]),
        ])

    story.append(make_table(bm_rows, [3.3*cm, 1.4*cm, 1.5*cm, 1.3*cm, 1.4*cm, 1.4*cm, 1.4*cm, 1.4*cm, 1.55*cm, 1.55*cm]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            "<b>Lecture BloodMNIST 64x64 :</b> le CNN clean s'effondre de 93.98% (A) à 10.26% (B) sur images corrompues. "
            "Le <b>Masked VAE 2D (Maxime)</b> obtient le meilleur PSNR a priori (18.79 dB vs 17.53 dB pour OpenCV Telea "
            "et 17.24 dB pour AmbientGAN 2D), mais le résultat s'inverse en tâche aval selon la configuration : en "
            "Config D (CNN clean figé), OpenCV Telea garde l'avantage (65.71% vs 53.96% VAE et 49.61% GAN) ; en "
            "revanche, en <b>Config E</b> (CNN ré-entraîné sur reconstructions), l'<b>AmbientGAN 2D (Paul)</b> atteint "
            "<b>88.66% d'accuracy (Macro-F1 = 87.28%, 93.6% de recovery)</b>, surpassant le Masked VAE (86.20%) et la "
            "Config C (+4.9 pts) grâce à des textures cellulaires plus nettes. L'export JSON de la Diffusion 2D "
            "BloodMNIST (Aurélien) s'intégrera directement via ce même script.",
            styles["Body"],
        )
    )

    # --- Section 4 : Visualisations & Analyses Qualitatives ---
    story.append(PageBreak())
    story.append(Paragraph("4. Analyses Visuelles : Erreur en Fonction de k et Grilles Comparatives", styles["H1"]))

    add_figure(
        story,
        FIGURES_DIR / "part1_baselines_vae" / "quijote_mae_vs_k_part1.png",
        "Figure 1 (Partie 1 — Maxime) : Erreur a priori MAE sur log10 P(k) en fonction du nombre d'onde k (bins manquants uniquement) pour les baselines et le Masked VAE 1D.",
        styles,
        max_height_cm=6.8,
    )
    add_figure(
        story,
        FIGURES_DIR / "part3_diffusion_synthese" / "diffusion_pk_mae_vs_k.png",
        "Figure 2 (Partie 3 — Aurélien) : Erreur MAE en fonction de k obtenue par la Diffusion masquée 1D sur Quijote P(k) — réduction drastique de l'erreur sur toute la gamme spectrale.",
        styles,
        max_height_cm=6.8,
    )
    add_figure(
        story,
        FIGURES_DIR / "part2_gan" / "gan_pk_mae_vs_k.png",
        "Figure 3 (Partie 2 — Paul) : Erreur a priori MAE sur log10 P(k) en fonction du nombre d'onde k pour l'AmbientGAN 1D (RMSE = 0.0207, MAE = 0.0087 sur bins manquants).",
        styles,
        max_height_cm=6.2,
    )
    add_figure(
        story,
        FIGURES_DIR / "part2_gan" / "gan_pk_examples.png",
        "Figure 4 (Partie 2 — Paul) : Exemples de spectres Quijote P(k) reconstruits par AmbientGAN 1D (gris = clean éval, bleu = reconstruction, points noirs = bins observés).",
        styles,
        max_height_cm=5.5,
    )

    story.append(PageBreak())
    add_figure(
        story,
        FIGURES_DIR / "part1_baselines_vae" / "bloodmnist_grid_baseline_opencv_telea.png",
        "Figure 5 (Partie 1 — Maxime) : Grille BloodMNIST Clean / Corrupted / OpenCV Telea. Les pixels isolés sont bien comblés, mais le noyau central est flouté/effacé.",
        styles,
        max_height_cm=6.5,
    )
    add_figure(
        story,
        FIGURES_DIR / "part1_baselines_vae" / "bloodmnist_grid_masked_vae.png",
        "Figure 6 (Partie 1 — Maxime) : Grille BloodMNIST Clean / Corrupted / Masked Conv2D VAE. La morphologie globale est mieux préservée (PSNR 18.79 dB), mais avec un léger lissage.",
        styles,
        max_height_cm=6.5,
    )
    add_figure(
        story,
        FIGURES_DIR / "part2_gan" / "bloodmnist_grid_gan.png",
        "Figure 7 (Partie 2 — Paul) : Grille comparative BloodMNIST Clean / Corrupted / AmbientGAN 2D (U-Net + PatchGAN) — textures cellulaires nettes permettant 88.66% d'accuracy en Config E (93.6% de recovery).",
        styles,
        max_height_cm=6.5,
    )

    # --- Section 5 : Réponses aux 5 Questions Clés ---
    story.append(PageBreak())
    story.append(Paragraph("5. Réponses Argumentées aux 5 Questions Clés du Sujet", styles["H1"]))

    qas = [
        (
            "Q1. Quelle méthode performe le mieux au niveau données (a priori) et au niveau tâche (a posteriori) ? Les deux niveaux concordent-ils ?",
            "Sur <b>Quijote P(k)</b>, la <b>Diffusion 1D</b> domine nettement les deux niveaux (RMSE = 0.0111, R2_D = 0.6216, "
            "R2_E = 0.6368, ~89% de recovery), suivie de l'<b>AmbientGAN 1D</b> (RMSE = 0.0207, R2_D = 0.4586, R2_E = 0.4796) "
            "et du <b>Masked VAE 1D</b> (RMSE = 0.0210, R2_D = 0.4472). Cependant, <b>les deux niveaux ne concordent pas toujours</b> : "
            "sur BloodMNIST, le Masked VAE 2D obtient un meilleur PSNR a priori (18.79 dB) qu'OpenCV Telea (17.53 dB) et "
            "l'AmbientGAN 2D (17.24 dB), mais en <b>Config E</b> l'AmbientGAN 2D bat le VAE (88.66% vs 86.20% d'accuracy) "
            "car ses textures nettes sont plus discriminantes pour le CNN que le flou gaussien du VAE (qui pénalise aussi le "
            "VAE en Config D : 53.96% vs 65.71% pour OpenCV). De même sur P(k), l'interpolation linéaire a une MAE plus basse "
            "que le VAE/GAN (0.0042 vs 0.0087-0.0100) mais un R2_D bien inférieur (0.1607 vs 0.45-0.46) à cause des artefacts d'extrapolation aux bords en k.",
        ),
        (
            "Q2. Les modèles génératifs battent-ils les baselines simples ? Sur quel type de données ?",
            "<b>Oui sur Quijote P(k)</b> : en Config D, le Masked VAE (76.7%), l'AmbientGAN (77.5%) et surtout la Diffusion "
            "(88.4%) surclassent largement toutes les baselines (Mean 1.7%, Interpolation linéaire 57.5%, KNN 75.7%) ; en Config E, "
            "la Diffusion (89.4%) bat même l'interpolation linéaire log-log (87.5%). Sur <b>BloodMNIST</b>, les baselines locales "
            "(Mean, OpenCV Telea) ne possèdent aucun prior sémantique pour reconstruire un noyau cellulaire entièrement masqué par "
            "le bloc central de 25%, contrairement aux modèles génératifs (VAE, AmbientGAN, Diffusion) qui apprennent la "
            "distribution globale des cellules sanguines (l'AmbientGAN atteignant 88.66% en Config E, soit 93.6% de recovery).",
        ),
        (
            "Q3. La reconstruction est-elle plus utile pour le tabulaire ou pour les images ? Pourquoi ?",
            "En <b>Config D</b> (modèle aval déjà entraîné sur données propres), la reconstruction est indispensable sur les "
            "deux modalités (effondrement de R2 = 0.79 à -0.70 sur P(k) et de 93.98% à 10.26% sur BloodMNIST sans reconstruction). "
            "En revanche, en <b>Config E</b> (ré-entraînement autorisé), le gain par rapport à la Config C (corrupted -&gt; corrupted) "
            "est <b>nettement plus fort sur le tabulaire P(k)</b> (R2 passe de 0.3596 en C à 0.6368 avec Diffusion, soit +0.28), "
            "car la régression cosmologique exige une estimation précise de la forme continue du spectre sur 500 bins. Sur "
            "BloodMNIST, le CNN en Config C atteint déjà 83.75% en s'appuyant sur les 50% de pixels visibles (contours, cytoplasme).",
        ),
        (
            "Q4. Quels paramètres cosmologiques peuvent être récupérés, et lesquels ne le peuvent pas ?",
            "Les paramètres gouvernant l'amplitude globale et la forme macroscopique du spectre sont quasi intégralement "
            "récupérés : <b>s8</b> (R2 = 0.998 avec Diffusion, ~100% de recovery) et <b>Om</b> (position du turnover, R2 = 0.961, "
            "96% de recovery), suivis de <b>ns</b> (pente spectrale, R2 = 0.745). À l'inverse, <b>Ob</b> (R2 = 0.14-0.19 contre "
            "0.535 en Config A) et <b>h</b> (R2 = 0.27-0.30 contre 0.561 en Config A) sont très difficiles à récupérer car ils "
            "encodent les oscillations baryoniques fines (BAO) et des dégénérescences subtiles détruites par le masquage de 75%.",
        ),
        (
            "Q5. Quels sont les risques des données reconstruites (valeurs plausibles mais fausses) ?",
            "Le danger principal est celui des <b>hallucinations réalistes mais erronées</b> : "
            "(1) En <b>imagerie médicale (BloodMNIST)</b>, un modèle génératif (GAN ou Diffusion) peut synthétiser un noyau "
            "lobé ou des granulations très nettes correspondant à une autre classe de leucocyte, induisant un faux diagnostic "
            "avec une confiance élevée du classifieur. "
            "(2) En <b>physique / cosmologie (Quijote)</b>, le modèle tend à injecter le prior moyen du jeu d'entraînement "
            "dans les bins manquants, ce qui introduit un biais systématique sur les paramètres rares et sous-estime "
            "artificiellement les barres d'erreur. En pratique, toute donnée reconstruite doit être accompagnée d'une "
            "incertitude épistémique (variance multi-échantillons) et ne jamais être confondue avec une mesure physique directe.",
        ),
    ]

    for q, a in qas:
        story.append(Paragraph(q, styles["H2"]))
        story.append(Paragraph(a, styles["Body"]))

    story.append(Spacer(1, 0.3 * cm))
    story.append(
        Paragraph(
            "<b>Conclusion :</b> Ce projet démontre qu'il est possible d'entraîner efficacement des VAE, GAN et modèles "
            "de Diffusion exclusivement sur données corrompues (sans aucune fuite de données propres) en combinant "
            "masquage de la fonction de coût, auto-supervision et opérateurs de corruption. La Diffusion masquée s'impose "
            "comme la méthode la plus précise sur données physiques 1D (~89% de recovery), tandis que l'analyse croisée "
            "sur BloodMNIST souligne l'importance critique de mesurer à la fois la fidélité pixel, la performance aval et "
            "les risques d'hallucinations.",
            styles["Callout"],
        )
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"PDF_GENERATED: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_report()
