"""Create an aesthetic, schema-driven 16:9 presentation."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "Image_Search_by_Visual_Similarity.pptx"

WHITE = RGBColor(255, 255, 255)
INK = RGBColor(31, 40, 54)
GRAY = RGBColor(103, 112, 124)
LINE = RGBColor(221, 226, 233)
BLUE = RGBColor(54, 102, 164)
BLUE2 = RGBColor(93, 154, 210)
TEAL = RGBColor(43, 145, 148)
GOLD = RGBColor(219, 159, 55)
CORAL = RGBColor(203, 105, 91)
GREEN = RGBColor(48, 137, 92)
PALE_BLUE = RGBColor(235, 243, 250)
PALE_TEAL = RGBColor(230, 247, 246)
PALE_GOLD = RGBColor(251, 244, 226)
PALE_CORAL = RGBColor(252, 237, 234)
PALE_GRAY = RGBColor(246, 247, 249)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)


def background(slide):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE


def text(slide, value, x, y, w, h, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.text = value
    paragraph.alignment = align
    paragraph.space_after = Pt(0)
    run = paragraph.runs[0]
    run.font.name = "Aptos"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def shape(slide, kind, x, y, w, h, fill=WHITE, line=LINE, radius=False):
    item = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    item.fill.solid()
    item.fill.fore_color.rgb = fill
    item.line.color.rgb = line
    item.line.width = Pt(1)
    return item


def card(slide, x, y, w, h, fill=WHITE, line_color=LINE):
    return shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill, line_color)


def circle(slide, x, y, d, fill, label="", label_color=WHITE, size=16):
    shape(slide, MSO_SHAPE.OVAL, x, y, d, d, fill, fill)
    if label:
        text(slide, label, x, y, d, d, size=size, color=label_color, bold=True, align=PP_ALIGN.CENTER)


def arrow(slide, x, y, w=0.55, color=GRAY):
    item = slide.shapes.add_shape(MSO_SHAPE.CHEVRON, Inches(x), Inches(y), Inches(w), Inches(0.34))
    item.fill.solid()
    item.fill.fore_color.rgb = color
    item.line.fill.background()


def title(slide, heading, subtitle, number):
    text(slide, heading, 0.65, 0.32, 11.2, 0.48, size=28, color=INK, bold=True)
    text(slide, subtitle, 0.65, 0.82, 11.2, 0.32, size=13, color=GRAY)
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.65), Inches(1.20), Inches(12.68), Inches(1.20))
    line.line.color.rgb = LINE
    line.line.width = Pt(1)
    text(slide, f"{number:02d}", 12.10, 7.05, 0.55, 0.20, size=9, color=GRAY, align=PP_ALIGN.RIGHT)


def footer(slide):
    text(slide, "Image Search by Visual Similarity", 0.65, 7.05, 5.0, 0.20, size=9, color=GRAY)


def node(slide, x, y, w, h, title_text, sub_text="", accent=BLUE, pale=PALE_BLUE):
    card(slide, x, y, w, h, pale, pale)
    circle(slide, x + 0.18, y + 0.18, 0.38, accent)
    text(slide, title_text, x + 0.68, y + 0.13, w - 0.86, 0.32, size=15, color=INK, bold=True)
    if sub_text:
        text(slide, sub_text, x + 0.68, y + 0.48, w - 0.86, 0.42, size=11, color=GRAY)


def metric(slide, x, value, label, accent=BLUE):
    text(slide, value, x, 2.10, 3.55, 0.68, size=38, color=accent, bold=True, align=PP_ALIGN.CENTER)
    text(slide, label, x, 2.82, 3.55, 0.38, size=14, color=GRAY, align=PP_ALIGN.CENTER)


def bar(slide, x, y, w, value, maximum, color):
    card(slide, x, y, w, 0.25, PALE_GRAY, PALE_GRAY)
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w * value / maximum, 0.25, color, color)


# 1 — Cover
slide = prs.slides.add_slide(prs.slide_layouts[6])
background(slide)
text(slide, "IMAGE SEARCH", 0.78, 1.18, 7.5, 0.72, size=42, color=INK, bold=True)
text(slide, "BY VISUAL SIMILARITY", 0.78, 1.92, 8.5, 0.72, size=42, color=BLUE, bold=True)
text(slide, "Recherche locale par couleur & forme", 0.80, 2.92, 7.2, 0.38, size=19, color=GRAY)

circle(slide, 9.45, 1.25, 1.15, BLUE, "1", size=22)
circle(slide, 10.82, 2.05, 1.15, TEAL, "2", size=22)
circle(slide, 9.45, 3.10, 1.15, GOLD, "3", size=22)
arrow(slide, 10.36, 2.22, 0.40, BLUE2)
arrow(slide, 10.36, 3.12, 0.40, GOLD)
text(slide, "Données", 9.13, 4.53, 1.80, 0.30, size=13, color=GRAY, bold=True, align=PP_ALIGN.CENTER)
text(slide, "Forme", 10.50, 4.53, 1.80, 0.30, size=13, color=GRAY, bold=True, align=PP_ALIGN.CENTER)
text(slide, "Couleur", 9.13, 5.03, 1.80, 0.30, size=13, color=GRAY, bold=True, align=PP_ALIGN.CENTER)

text(slide, "Nisrine Amroug", 0.80, 5.35, 2.8, 0.30, size=15, color=INK, bold=True)
text(slide, "Khadija Jouichat", 3.72, 5.35, 2.8, 0.30, size=15, color=INK, bold=True)
text(slide, "Lina Moussaoui", 6.64, 5.35, 2.8, 0.30, size=15, color=INK, bold=True)
text(slide, "Projet académique • 2026–2027", 0.80, 5.85, 6.2, 0.30, size=13, color=GRAY)

# 2 — Objective
slide = prs.slides.add_slide(prs.slide_layouts[6])
background(slide)
title(slide, "Objectif", "Une image requête, une collection locale, des résultats visuels.", 2)

node(slide, 0.72, 2.05, 2.65, 1.15, "IMAGE", "JPG • JPEG • PNG", BLUE, PALE_BLUE)
arrow(slide, 3.55, 2.47, 0.55, BLUE)
node(slide, 4.30, 2.05, 2.65, 1.15, "ANALYSE", "Couleur ou forme", TEAL, PALE_TEAL)
arrow(slide, 7.13, 2.47, 0.55, TEAL)
node(slide, 7.88, 2.05, 2.65, 1.15, "TOP-K", "Galerie classée", GOLD, PALE_GOLD)
arrow(slide, 10.71, 2.47, 0.55, GOLD)
circle(slide, 11.55, 2.20, 0.82, CORAL, "✓", size=25)

card(slide, 0.72, 4.15, 11.91, 1.45, PALE_GRAY, PALE_GRAY)
text(slide, "Deux modes", 1.05, 4.45, 2.2, 0.35, size=16, color=GRAY, bold=True)
circle(slide, 3.05, 4.42, 0.75, BLUE, "C", size=20)
text(slide, "Couleur", 3.95, 4.45, 2.0, 0.30, size=17, color=INK, bold=True)
circle(slide, 6.40, 4.42, 0.75, TEAL, "F", size=20)
text(slide, "Forme", 7.30, 4.45, 2.0, 0.30, size=17, color=INK, bold=True)
footer(slide)

# 3 — Architecture
slide = prs.slides.add_slide(prs.slide_layouts[6])
background(slide)
title(slide, "Architecture", "Un pipeline séparé, testable et réutilisable.", 3)

nodes = [
    ("UI", "Upload • mode • K", BLUE, PALE_BLUE),
    ("LOADER", "Validation", TEAL, PALE_TEAL),
    ("PREP", "512 px", GOLD, PALE_GOLD),
    ("FEATURES", "HSV • contour", CORAL, PALE_CORAL),
    ("CACHE", "Réutilisation", BLUE, PALE_BLUE),
    ("SCORE", "Distance", TEAL, PALE_TEAL),
    ("RANK", "Top-K", GOLD, PALE_GOLD),
]
for i, (t, s, c, p) in enumerate(nodes):
    x = 0.72 + i * 1.72
    node(slide, x, 2.15, 1.48, 1.10, t, s, c, p)
    if i < len(nodes) - 1:
        arrow(slide, x + 1.50, 2.53, 0.20, GRAY)

card(slide, 0.72, 4.20, 11.91, 1.35, PALE_GRAY, PALE_GRAY)
text(slide, "Entrée", 1.05, 4.55, 1.1, 0.30, size=13, color=GRAY, bold=True)
text(slide, "Image requête", 2.15, 4.48, 2.2, 0.35, size=17, color=INK, bold=True)
arrow(slide, 4.45, 4.53, 0.42, GRAY)
text(slide, "Sortie", 5.05, 4.55, 1.1, 0.30, size=13, color=GRAY, bold=True)
text(slide, "Galerie + score + temps", 6.15, 4.48, 4.5, 0.35, size=17, color=INK, bold=True)
footer(slide)

# 4 — Team
slide = prs.slides.add_slide(prs.slide_layouts[6])
background(slide)
title(slide, "Répartition", "Trois responsabilités, un seul système.", 4)

for i, (name, role, accent, pale, items) in enumerate([
    ("Nisrine", "DONNÉES", BLUE, PALE_BLUE, ["Chargement", "Prétraitement", "Cache"]),
    ("Khadija", "FORME", TEAL, PALE_TEAL, ["Segmentation", "Contours", "Évaluation"]),
    ("Lina", "COULEUR", GOLD, PALE_GOLD, ["Histogrammes", "Ranking", "Interface"]),
]):
    x = 0.72 + i * 4.05
    card(slide, x, 1.75, 3.65, 4.15, WHITE, LINE)
    circle(slide, x + 0.28, 2.05, 0.62, accent, str(i + 1), size=18)
    text(slide, name, x + 1.05, 2.10, 2.35, 0.35, size=20, color=INK, bold=True)
    text(slide, role, x + 1.05, 2.52, 2.35, 0.30, size=12, color=accent, bold=True)
    for j, item in enumerate(items):
        node(slide, x + 0.28, 3.15 + j * 0.72, 3.09, 0.55, item, "", accent, pale)
footer(slide)

# 5 — Nisrine
slide = prs.slides.add_slide(prs.slide_layouts[6])
background(slide)
title(slide, "Nisrine Amroug", "Données & pipeline.", 5)

node(slide, 0.72, 2.10, 2.15, 1.12, "LECTURE", "JPG • JPEG • PNG", BLUE, PALE_BLUE)
arrow(slide, 3.05, 2.50, 0.45, BLUE)
node(slide, 3.70, 2.10, 2.15, 1.12, "INDEX", "Chemins • labels", TEAL, PALE_TEAL)
arrow(slide, 6.03, 2.50, 0.45, TEAL)
node(slide, 6.68, 2.10, 2.15, 1.12, "PREP", "512 px", GOLD, PALE_GOLD)
arrow(slide, 9.01, 2.50, 0.45, GOLD)
node(slide, 9.66, 2.10, 2.15, 1.12, "CACHE", "Réutilisation", CORAL, PALE_CORAL)

card(slide, 0.72, 4.25, 11.91, 1.25, PALE_GRAY, PALE_GRAY)
text(slide, "Entrée commune", 1.05, 4.58, 2.2, 0.32, size=13, color=GRAY, bold=True)
text(slide, "Une même préparation pour Couleur et Forme", 3.35, 4.51, 7.8, 0.42, size=18, color=INK, bold=True)
footer(slide)

# 6 — Khadija
slide = prs.slides.add_slide(prs.slide_layouts[6])
background(slide)
title(slide, "Khadija Jouichat", "Recherche par forme.", 6)

node(slide, 0.72, 2.05, 2.10, 1.15, "FOND", "Contraste LAB", TEAL, PALE_TEAL)
arrow(slide, 3.00, 2.48, 0.45, TEAL)
node(slide, 3.65, 2.05, 2.10, 1.15, "MASQUE", "Otsu", BLUE, PALE_BLUE)
arrow(slide, 5.93, 2.48, 0.45, BLUE)
node(slide, 6.58, 2.05, 2.10, 1.15, "CONTOUR", "Fourier", GOLD, PALE_GOLD)
arrow(slide, 8.86, 2.48, 0.45, GOLD)
node(slide, 9.51, 2.05, 2.10, 1.15, "DISTANCE", "Standardisée", CORAL, PALE_CORAL)

card(slide, 0.72, 4.22, 11.91, 1.38, PALE_TEAL, PALE_TEAL)
text(slide, "Résultat", 1.05, 4.58, 1.4, 0.30, size=13, color=TEAL, bold=True)
text(slide, "11.96% Top-1 • 27.45% Top-10 • 0.054 s", 2.48, 4.48, 8.80, 0.42, size=21, color=INK, bold=True)
footer(slide)

# 7 — Lina
slide = prs.slides.add_slide(prs.slide_layouts[6])
background(slide)
title(slide, "Lina Moussaoui", "Couleur, ranking & interface.", 7)

node(slide, 0.72, 2.05, 2.10, 1.15, "HSV", "8 × 8 × 8", BLUE, PALE_BLUE)
arrow(slide, 3.00, 2.48, 0.45, BLUE)
node(slide, 3.65, 2.05, 2.10, 1.15, "MÉTRIQUE", "Bhattacharyya", TEAL, PALE_TEAL)
arrow(slide, 5.93, 2.48, 0.45, TEAL)
node(slide, 6.58, 2.05, 2.10, 1.15, "RANKING", "Tri stable", GOLD, PALE_GOLD)
arrow(slide, 8.86, 2.48, 0.45, GOLD)
node(slide, 9.51, 2.05, 2.10, 1.15, "STREAMLIT", "Galerie", CORAL, PALE_CORAL)

card(slide, 0.72, 4.22, 11.91, 1.38, PALE_BLUE, PALE_BLUE)
text(slide, "Interface", 1.05, 4.58, 1.4, 0.30, size=13, color=BLUE, bold=True)
text(slide, "Image • Mode • K • Score • Nom • Temps", 2.48, 4.48, 8.80, 0.42, size=21, color=INK, bold=True)
footer(slide)

# 8 — Dataset
slide = prs.slides.add_slide(prs.slide_layouts[6])
background(slide)
title(slide, "Dataset", "Caltech-101 — split déterministe.", 8)

metric(slide, 0.72, "510", "requêtes", BLUE)
metric(slide, 4.78, "8 634", "références", TEAL)
metric(slide, 8.84, "102", "catégories", GOLD)

card(slide, 0.72, 4.10, 11.91, 1.45, PALE_GRAY, PALE_GRAY)
circle(slide, 1.10, 4.47, 0.70, BLUE, "5", size=18)
text(slide, "requêtes / catégorie", 2.00, 4.49, 3.0, 0.34, size=16, color=INK, bold=True)
circle(slide, 5.35, 4.47, 0.70, TEAL, "42", size=16)
text(slide, "seed", 6.25, 4.49, 1.2, 0.34, size=16, color=INK, bold=True)
circle(slide, 8.05, 4.47, 0.70, GOLD, "0", size=18)
text(slide, "chevauchement", 8.95, 4.49, 3.0, 0.34, size=16, color=INK, bold=True)
footer(slide)

# 9 — Metrics
slide = prs.slides.add_slide(prs.slide_layouts[6])
background(slide)
title(slide, "Métriques Color", "Même histogramme • même dataset.", 9)

metrics = [
    ("Bhattacharyya", 19.61, BLUE, PALE_BLUE),
    ("Intersection", 19.41, TEAL, PALE_TEAL),
    ("Corrélation", 17.06, GOLD, PALE_GOLD),
    ("Chi-square", 11.18, CORAL, PALE_CORAL),
]
for i, (name, value, accent, pale) in enumerate(metrics):
    y = 1.68 + i * 1.05
    card(slide, 0.72, y, 11.91, 0.76, pale, pale)
    text(slide, name, 1.05, y + 0.12, 3.0, 0.40, size=17, color=INK, bold=(i == 0))
    bar(slide, 4.20, y + 0.25, 6.15, value, 22.0, accent)
    text(slide, f"{value:.2f}%", 10.65, y + 0.12, 1.25, 0.40, size=17, color=accent, bold=True, align=PP_ALIGN.RIGHT)
    if i == 0:
        text(slide, "CHOIX", 11.90, y + 0.12, 0.55, 0.40, size=10, color=accent, bold=True, align=PP_ALIGN.RIGHT)
footer(slide)

# 10 — Results
slide = prs.slides.add_slide(prs.slide_layouts[6])
background(slide)
title(slide, "Résultats réels", "Caltech-101 • 510 requêtes.", 10)

rows = [
    ("Color • Bhattacharyya", 19.61, 32.75, 40.98, BLUE),
    ("Color • Intersection", 19.41, 31.76, 38.43, TEAL),
    ("Shape • Fourier", 11.96, 21.76, 27.45, GOLD),
]
text(slide, "TOP-1", 6.30, 1.52, 1.2, 0.30, size=12, color=GRAY, bold=True, align=PP_ALIGN.CENTER)
text(slide, "TOP-5", 8.25, 1.52, 1.2, 0.30, size=12, color=GRAY, bold=True, align=PP_ALIGN.CENTER)
text(slide, "TOP-10", 10.20, 1.52, 1.2, 0.30, size=12, color=GRAY, bold=True, align=PP_ALIGN.CENTER)

for i, (name, top1, top5, top10, accent) in enumerate(rows):
    y = 2.05 + i * 1.15
    card(slide, 0.72, y, 11.91, 0.88, PALE_GRAY if i else PALE_BLUE, PALE_GRAY if i else PALE_BLUE)
    text(slide, name, 1.05, y + 0.18, 4.8, 0.35, size=17, color=INK, bold=(i == 0))
    text(slide, f"{top1:.2f}%", 6.30, y + 0.18, 1.2, 0.35, size=18, color=accent, bold=True, align=PP_ALIGN.CENTER)
    text(slide, f"{top5:.2f}%", 8.25, y + 0.18, 1.2, 0.35, size=18, color=accent, bold=True, align=PP_ALIGN.CENTER)
    text(slide, f"{top10:.2f}%", 10.20, y + 0.18, 1.2, 0.35, size=18, color=accent, bold=True, align=PP_ALIGN.CENTER)

card(slide, 0.72, 5.72, 11.91, 0.82, PALE_TEAL, PALE_TEAL)
text(slide, "Color > Shape", 1.05, 5.92, 2.2, 0.30, size=16, color=TEAL, bold=True)
text(slide, "sur tous les cutoffs évalués", 3.40, 5.92, 5.2, 0.30, size=16, color=INK)
footer(slide)

# 11 — Strengths & limits
slide = prs.slides.add_slide(prs.slide_layouts[6])
background(slide)
title(slide, "Lecture du projet", "Points forts & limites.", 11)

card(slide, 0.72, 1.72, 5.62, 4.45, PALE_TEAL, PALE_TEAL)
text(slide, "POINTS FORTS", 1.05, 2.05, 3.5, 0.35, size=15, color=TEAL, bold=True)
for i, (label, color) in enumerate([
    ("Deux modes expliquables", TEAL),
    ("Architecture modulaire", TEAL),
    ("Cache des features", TEAL),
    ("82 tests réussis", TEAL),
]):
    circle(slide, 1.05, 2.72 + i * 0.66, 0.34, color, "✓", size=12)
    text(slide, label, 1.55, 2.70 + i * 0.66, 4.20, 0.40, size=16, color=INK)

card(slide, 6.99, 1.72, 5.64, 4.45, PALE_CORAL, PALE_CORAL)
text(slide, "LIMITES", 7.32, 2.05, 3.5, 0.35, size=15, color=CORAL, bold=True)
for i, (label, color) in enumerate([
    ("Couleur → éclairage", CORAL),
    ("Forme → fond", CORAL),
    ("Segmentation classique", CORAL),
    ("Pas de deep learning", CORAL),
]):
    circle(slide, 7.32, 2.72 + i * 0.66, 0.34, color, "!", size=12)
    text(slide, label, 7.82, 2.70 + i * 0.66, 4.20, 0.40, size=16, color=INK)
footer(slide)

# 12 — Demo
slide = prs.slides.add_slide(prs.slide_layouts[6])
background(slide)
title(slide, "Démonstration", "Une recherche complète en quatre étapes.", 12)

steps = [
    ("1", "CHARGER", "Image requête", BLUE, PALE_BLUE),
    ("2", "CHOISIR", "Color / Shape", TEAL, PALE_TEAL),
    ("3", "CONFIGURER", "K", GOLD, PALE_GOLD),
    ("4", "AFFICHER", "Top-K", CORAL, PALE_CORAL),
]
for i, (num, title_text, sub, accent, pale) in enumerate(steps):
    x = 0.72 + i * 3.02
    card(slide, x, 1.92, 2.66, 2.15, pale, pale)
    circle(slide, x + 0.25, 2.25, 0.60, accent, num, size=18)
    text(slide, title_text, x + 0.25, 3.05, 2.15, 0.32, size=15, color=accent, bold=True)
    text(slide, sub, x + 0.25, 3.45, 2.15, 0.35, size=16, color=INK, bold=True)
    if i < 3:
        arrow(slide, x + 2.72, 2.82, 0.28, GRAY)

card(slide, 0.72, 4.72, 11.91, 1.05, PALE_GRAY, PALE_GRAY)
text(slide, "LANCER", 1.05, 5.07, 1.2, 0.30, size=12, color=GRAY, bold=True)
text(slide, "uv run streamlit run src/image_search/app.py", 2.55, 4.99, 9.10, 0.42, size=19, color=BLUE, bold=True)
text(slide, "Merci", 0.72, 6.33, 2.2, 0.40, size=24, color=INK, bold=True)
text(slide, "Nisrine • Khadija • Lina", 8.65, 6.40, 3.55, 0.30, size=13, color=GRAY, align=PP_ALIGN.RIGHT)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUTPUT)
print(OUTPUT)
