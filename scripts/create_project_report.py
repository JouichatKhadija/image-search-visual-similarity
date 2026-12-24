"""Create a detailed narrative ten-page Word report without bullets or tables."""

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "Rapport_Projet_Image_Search_10_Pages.docx"

NAVY = RGBColor(31, 53, 87)
BLUE = RGBColor(49, 90, 134)
DARK = RGBColor(32, 42, 58)
GRAY = RGBColor(102, 112, 133)

doc = Document()
section = doc.sections[0]
section.top_margin = Inches(0.62)
section.bottom_margin = Inches(0.62)
section.left_margin = Inches(0.78)
section.right_margin = Inches(0.78)
section.header_distance = Inches(0.28)
section.footer_distance = Inches(0.28)

normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(10.5)
normal.font.color.rgb = DARK
normal.paragraph_format.space_after = Pt(7)
normal.paragraph_format.line_spacing = 1.12

for name, size, color in [
    ("Title", 31, NAVY),
    ("Heading 1", 18, NAVY),
    ("Heading 2", 12.5, BLUE),
]:
    style = doc.styles[name]
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.bold = True
    style.font.color.rgb = color
    style.paragraph_format.space_before = Pt(5)
    style.paragraph_format.space_after = Pt(7)


header = section.header
hp = header.paragraphs[0]
hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
hr = hp.add_run("Image Search by Visual Similarity")
hr.font.name = "Times New Roman"
hr.font.size = Pt(8)
hr.font.color.rgb = GRAY

footer = section.footer
fp = footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fr = fp.add_run("Projet académique — 2026–2027  |  ")
fr.font.name = "Times New Roman"
fr.font.size = Pt(8)
fr.font.color.rgb = GRAY
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
fp._p.append(field)


def page_break():
    doc.add_page_break()


def heading(text, level=1):
    doc.add_heading(text, level=level)


def paragraph(text, lead=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(7)
    p.paragraph_format.line_spacing = 1.12
    if lead and text.startswith(lead):
        r1 = p.add_run(lead)
        r1.bold = True
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(10.5)
        r1.font.color.rgb = DARK
        r2 = p.add_run(text[len(lead):])
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(10.5)
        r2.font.color.rgb = DARK
    else:
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(10.5)
        r.font.color.rgb = DARK
    return p


def no_table_spacer():
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)


# PAGE 1
p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(100)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Classe 5IAD, groupe 1")
r.font.name = "Times New Roman"
r.font.size = Pt(14)
r.font.color.rgb = BLUE

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Module : Vision par ordinateur")
r.font.name = "Times New Roman"
r.font.size = Pt(13)
r.font.bold = True

p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(38)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("RAPPORT DE PROJET")
r.font.name = "Times New Roman"
r.font.size = Pt(31)
r.font.bold = True
r.font.color.rgb = NAVY

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Image Search by Visual Similarity")
r.font.name = "Times New Roman"
r.font.size = Pt(21)
r.font.bold = True
r.font.color.rgb = BLUE

p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(14)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Recherche locale d’images par couleur et par forme")
r.font.name = "Times New Roman"
r.font.size = Pt(13)
r.font.color.rgb = GRAY

p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(70)
p.alignment = WD_ALIGN_PARAGRAPH.LEFT
r = p.add_run("Réalisé par :")
r.font.name = "Times New Roman"
r.font.size = Pt(11)
r.font.bold = True
for name in ("Nisrine Amroug", "Khadija Jouichat", "Lina Moussaoui"):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.10)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(name)
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)

p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(16)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Décembre 2026")
r.font.name = "Times New Roman"
r.font.size = Pt(12)
r.font.bold = True

# PAGE 2
page_break()
heading("Résumé")
paragraph(
    "Ce projet développe un système local de recherche d’images par contenu visuel, "
    "connu sous l’expression Content-Based Image Retrieval ou CBIR. L’utilisateur "
    "sélectionne une image requête au format JPG, JPEG ou PNG, choisit la recherche "
    "par Couleur ou par Forme, puis indique le nombre de résultats K. Le système "
    "compare ensuite la requête à une collection locale de références et affiche une "
    "galerie ordonnée. La recherche ne repose ni sur les noms de fichiers ni sur des "
    "annotations textuelles : elle utilise exclusivement des propriétés visuelles "
    "calculées à partir des pixels."
)
paragraph(
    "Dans la branche Couleur, chaque image est convertie en espace HSV. Un histogramme "
    "3D normalisé de taille 8×8×8 est calculé pour représenter la distribution des "
    "teintes, saturations et valeurs. Quatre métriques ont été étudiées : distance de "
    "Bhattacharyya, intersection d’histogrammes, corrélation et Chi-square. "
    "Bhattacharyya a été retenue comme métrique principale parce qu’elle fournit une "
    "distance claire et régulière pour des histogrammes normalisés."
)
paragraph(
    "Dans la branche Forme, une segmentation estime le fond de l’image, puis extrait "
    "le contour principal. Les coordonnées du contour sont rééchantillonnées et "
    "transformées en descripteur par les premières harmoniques Fourier. Une distance "
    "Euclidienne standardisée est ensuite appliquée aux descripteurs normalisés."
)
paragraph(
    "L’évaluation a été réalisée sur un split Caltech-101 contenant 510 images requêtes "
    "et 8 634 images de référence réparties dans 102 catégories. Bhattacharyya atteint "
    "19,61 % de Top-1, 32,75 % de Top-5 et 40,98 % de Top-10. Le mode Shape atteint "
    "11,96 %, 21,76 % et 27,45 % aux mêmes seuils. Aucun descripteur n’est manquant "
    "dans l’évaluation réelle. Ces résultats montrent que le contenu couleur est plus "
    "discernable sur ce dataset, tandis que le mode forme reste une alternative explicable "
    "mais sensible à la qualité de segmentation."
)

heading("Sommaire", level=1)
paragraph("1. Introduction et objectifs")
paragraph("2. Périmètre et architecture du système")
paragraph("3. Dataset, prétraitement et gouvernance")
paragraph("4. Contribution de Nisrine Amroug")
paragraph("5. Contribution de Khadija Jouichat")
paragraph("6. Contribution de Lina Moussaoui")
paragraph("7. Évaluation, intégration et interface")
paragraph("8. Résultats, limites et conclusion")

# PAGE 3
page_break()
heading("1. Introduction et objectifs")
heading("1.1 Contexte", level=2)
paragraph(
    "Le développement des collections numériques rend insuffisante une recherche "
    "fondée uniquement sur des mots-clés ou des annotations. Dans de nombreux cas, "
    "l’utilisateur ne possède pas la description exacte de l’objet recherché, ou "
    "l’image ne contient aucun label fiable. Une recherche fondée sur les propriétés "
    "visuelles permet alors de retrouver des images proches à partir du contenu réel "
    "de l’image elle-même."
)
paragraph(
    "Le projet traite ce besoin dans un cadre académique limité aux méthodes "
    "classiques de vision par ordinateur. Il n’utilise pas d’embedding issu d’un "
    "réseau profond, de reconnaissance faciale ou de classification supervisée "
    "globale. Les méthodes choisies restent explicables : l’histogramme décrit "
    "comment les couleurs sont réparties, tandis que le contour décrit la géométrie "
    "visible de l’objet ou du fond."
)
heading("1.2 Problème traité", level=2)
paragraph(
    "Le problème consiste à représenter chaque image par un vecteur numérique fini, "
    "à comparer la requête à toutes les références compatibles, à interpréter "
    "correctement les scores produits, puis à retourner les K meilleurs résultats."
)
paragraph(
    "Pour la Couleur, une plus petite distance signifie une distribution plus "
    "proche. Pour la Forme, l’Euclidienne standardisée joue le même rôle. Cette "
    "interprétation doit être appliquée uniformément au classement afin d’éviter "
    "qu’une métrique de similarité soit traitée comme une distance ou inversement."
)
heading("1.3 Objectifs spécifiques", level=2)
paragraph(
    "Les objectifs sont de préparer un dataset local reproductible, d’appliquer "
    "un prétraitement identique aux requêtes et aux références, d’extraire un "
    "descripteur Couleur normalisé, d’expérimenter plusieurs métriques, d’extraire "
    "un descripteur Shape, de calculer les scores, de réaliser le classement Top-K "
    "et d’afficher les résultats dans une interface. Le projet cherche aussi à "
    "mesurer les performances, les temps d’exécution et les limites propres à "
    "chaque représentation."
)
heading("1.4 Critères de réussite", level=2)
paragraph(
    "Le système est considéré comme complet lorsque les images JPG, JPEG et PNG "
    "peuvent être chargées, les références peuvent être indexées, les descripteurs "
    "peuvent être précalculés, les deux modes peuvent être exécutés de bout en bout, "
    "les Top-K sont correctement ordonnés, les noms et scores sont affichés, le "
    "temps d’exécution est présenté et les erreurs principales sont traitées sans "
    "arrêt brutal. Ces conditions sont vérifiées par les 82 tests du projet et par "
    "les recherches réelles effectuées sur le dataset."
)

# PAGE 4
page_break()
heading("2. Périmètre et architecture du système")
heading("2.1 Périmètre réalisé", level=2)
paragraph(
    "Le produit final couvre toute la chaîne depuis la sélection d’une image jusqu’à "
    "l’affichage des correspondances. Il comprend un chargeur de données, un module "
    "de prétraitement, un extracteur de couleur HSV, un extracteur de forme, un moteur "
    "de cache, un moteur de similarité, un module de classement et une interface "
    "React. Le backend FastAPI relie l’interface aux fonctions Python du projet."
)
heading("2.2 Architecture logique", level=2)
paragraph(
    "Le workflow commence par l’import d’une image requête dans l’interface. "
    "L’API reçoit l’image, vérifie son format et la décode dans un tableau NumPy "
    "BGR. L’image est ensuite redimensionnée à une dimension maximale de 512 pixels "
    "sans modification du rapport hauteur/largeur."
)
paragraph(
    "Selon le mode choisi, l’image préparée est convertie en HSV pour la Couleur "
    "ou analysée pour produire un masque et un contour pour la Forme. Les descripteurs "
    "des références sont chargés depuis le cache ou calculés une fois pour la "
    "collection. Chaque descripteur de référence est comparé au descripteur requête "
    "afin de produire un score."
)
paragraph(
    "Les scores sont associés à l’identifiant relatif et au chemin de chaque image "
    "de référence. Le classement trie les distances par ordre croissant ou les "
    "similarités par ordre décroissant. Il sélectionne ensuite les K premiers éléments "
    "et renvoie les chemins nécessaires à l’affichage de la galerie."
)
heading("2.3 Principes d’intégration", level=2)
paragraph(
    "Tous les modules utilisent des paramètres identiques pour une requête et ses "
    "références. Les références ne sont pas chargées en mémoire pixels lors de "
    "l’indexation initiale : elles sont lues une à une lorsque les descripteurs "
    "doivent être construits. La modularité permet de tester chaque partie "
    "indépendamment."
)
paragraph(
    "La recherche reste exhaustive : toutes les références utilisables sont "
    "comparées. Cette approche convient au volume initial du projet et évite "
    "d’introduire une approximation liée à un index approximatif."
)
heading("2.4 Technologies employées", level=2)
paragraph(
    "Python 3.13 constitue le langage principal. OpenCV réalise les conversions "
    "HSV, les transformations morphologiques, les seuils et la détection des "
    "contours. NumPy permet le calcul des vecteurs et des histogrammes. FastAPI "
    "expose les services de recherche et React fournit l’interface interactive."
)
paragraph(
    "Le système utilise pytest pour les tests automatisés. Un cache atomique "
    "conserve les descripteurs de références, tandis que les scripts d’évaluation "
    "calculent les métriques Top-K, Precision@K et les temps d’exécution."
)

# PAGE 5
page_break()
heading("3. Dataset, prétraitement et gouvernance")
heading("3.1 Présentation du dataset", level=2)
paragraph(
    "Le système utilise le dataset Caltech-101, qui contient les catégories "
    "d’objets nécessaires à l’évaluation académique. Après préparation, le split "
    "contient 510 images requêtes et 8 634 images de référence dans 102 catégories."
)
paragraph(
    "La séparation est déterministe. Avec une graine fixée à 42, cinq images sont "
    "sélectionnées dans chaque catégorie pour former les requêtes. Toutes les autres "
    "images sont copiées dans la collection de référence. Cette procédure garantit "
    "qu’une même image n’appartienne pas aux deux ensembles."
)
heading("3.2 Prétraitement commun", level=2)
paragraph(
    "Toutes les images sont décodées en couleur BGR puis redimensionnées avec "
    "interpolation adaptée, sans agrandissement. Le maximum de largeur ou hauteur "
    "est fixé à 512 pixels. Cette limite contrôle le coût de calcul tout en "
    "préservant le rapport d’aspect."
)
paragraph(
    "La branche Couleur convertit ensuite l’image en HSV. La branche Forme peut "
    "passer par une conversion en niveaux de gris pour le fallback Otsu. Les "
    "requêtes et références suivent donc exactement la même séquence de "
    "prétraitement."
)
heading("3.3 Validation des données", level=2)
paragraph(
    "Le chargeur vérifie l’existence du dossier de référence, l’extension du "
    "fichier, la possibilité de décodage et les dimensions utiles de l’image. "
    "Une requête incorrecte produit une erreur explicite dans l’API et dans "
    "l’interface. Une référence illisible est ignorée avec avertissement afin "
    "qu’elle n’arrête pas la recherche entière."
)
heading("3.4 Gouvernance du cache", level=2)
paragraph(
    "Les descripteurs sont associés aux identifiants relatifs des images et "
    "conservés dans des fichiers compressés. Chaque entrée contient le nom du "
    "descripteur, ses paramètres, les identifiants connus et les métadonnées du "
    "dataset. Lorsque les paramètres ou les fichiers changent, le cache devient "
    "invalide et les vecteurs sont recalculés."
)
paragraph(
    "Cette stratégie améliore les performances des recherches répétées et "
    "conserve une traçabilité minimale sur les paramètres utilisés. Les images "
    "sans contour exploitable sont signalées comme des références sans descripteur "
    "plutôt qu’attribuées à un vecteur fictif."
)

# PAGE 6
page_break()
heading("4. Contribution de Nisrine Amroug")
heading("4.1 Rôle général", level=2)
paragraph(
    "Nisrine Amroug est responsable du socle de données. Son travail fournit les "
    "images validées, les représentations préparées et les descripteurs de référence "
    "réutilisables nécessaires aux branches Couleur et Forme."
)
heading("4.2 Chargement du dataset", level=2)
paragraph(
    "Le module de données parcourt récursivement le dossier configuré, ignore les "
    "extensions non prises en charge et construit des ImageRecord contenant un "
    "identifiant relatif, le chemin physique et éventuellement le label issu du "
    "dossier parent. Cette organisation permet d’identifier les catégories pour "
    "l’évaluation sans modifier les noms de fichiers."
)
paragraph(
    "Le chargement de la requête appelle une validation stricte. Si le chemin "
    "n’existe pas, si l’extension est interdite ou si OpenCV ne peut pas décoder "
    "l’image, une ImageValidationError claire est produite. Pour les références, "
    "le chargement capture l’erreur et poursuit avec les autres fichiers."
)
heading("4.3 Prétraitement commun", level=2)
paragraph(
    "Le module de prétraitement vérifie que les tableaux sont non vides, en BGR "
    "trois canaux et de type uint8. Il réduit ensuite les dimensions excédant 512 "
    "pixels tout en conservant le rapport hauteur/largeur. Le résultat est une "
    "copie ou une image redimensionnée qui constitue l’entrée commune."
)
heading("4.4 Cache des descripteurs", level=2)
paragraph(
    "FeatureCache stocke les vecteurs sous la forme d’une matrice NumPy compressée "
    "avec les identifiants associés. L’écriture utilise un fichier temporaire puis "
    "une substitution atomique afin d’éviter les fichiers incomplets. La lecture "
    "vérifie les dimensions, les valeurs finies, les identifiants connus et "
    "l’empreinte du dataset."
)
paragraph(
    "Ce cache améliore les recherches successives et permet à Lina et Khadija de "
    "réutiliser les mêmes références. Les tests vérifient le calcul initial, la "
    "réutilisation, le rafraîchissement après modification et l’extraction "
    "conjointe du prétraitement avec la mise en cache."
)
heading("4.5 Contribution aux tests", level=2)
paragraph(
    "Les travaux de Nisrine sont vérifiés par des tests de formats, de chemins "
    "inexistants, d’images corrompues, de dossiers vides, de labels de catégories "
    "et de récursivité. Les tests du cache vérifient aussi les descriptions "
    "incohérentes, les valeurs non finies et les caches corrompus."
)

# PAGE 7
page_break()
heading("5. Contribution de Khadija Jouichat")
heading("5.1 Prétraitement spécifique à la forme", level=2)
paragraph(
    "Khadija développe les fonctions de préparation du fond, de détection des "
    "contours et de calcul du descripteur de forme. Le principe consiste à "
    "distinguer les pixels proches de la couleur dominante des bordures des pixels "
    "potentiellement constituant l’objet."
)
paragraph(
    "Dans cette méthode, l’image est transformée en LAB. Une bande représentant "
    "5 % de chaque bordure est utilisée pour estimer la couleur médiane du fond. "
    "La distance LAB de chaque pixel à cette couleur est calculée, puis seuilée "
    "avec Otsu. Une fermeture morphologique ferme les petites interruptions."
)
heading("5.2 Sélection du contour", level=2)
paragraph(
    "Les contours externes sont détectés avec OpenCV. Le contour ayant la plus "
    "grande aire est retenu. Les contours dont la surface est inférieure à 0,2 % "
    "ou supérieure à 95 % de l’image sont considérés comme peu fiables. Dans ces "
    "cas, l’extracteur revient au seuil Otsu en niveaux de gris."
)
paragraph(
    "Cette stratégie est nécessaire parce qu’un seuil direct sur une image complexe "
    "peut choisir une zone de fond comme contour principal. Le fallback fournit "
    "cependant une représentation alternative lorsque le masque LAB est inutilisable."
)
heading("5.3 Descripteur Fourier", level=2)
paragraph(
    "Le contour est simplifié puis rééchantillonné sur 128 positions régulièrement "
    "espacées selon la longueur d’arc. Une transformée de Fourier calcule le "
    "spectre du signal complexe formé par les coordonnées x et y. Les magnitudes "
    "des harmoniques 1 à 16 sont conservées."
)
paragraph(
    "Le descripteur est normalisé par la norme du spectre non DC. Cette "
    "normalisation supprime les variations d’échelle. Les magnitudes rendent le "
    "descripteur indépendant du point de départ du contour, tandis que le "
    "rééchantillonnage réduit l’effet du nombre initial de points."
)
heading("5.4 Distance et évaluation", level=2)
paragraph(
    "Les vecteurs de forme sont comparés par une distance Euclidienne "
    "standardisée. Chaque composante est divisée par son écart-type estimé sur "
    "les références. Cette normalisation évite qu’une composante à forte variance "
    "domine les autres."
)
paragraph(
    "Sur les 510 requêtes réelles, le mode Shape atteint 11,96 % de Top-1, "
    "21,76 % de Top-5 et 27,45 % de Top-10. Sa Precision@5 vaut 8,59 % et sa "
    "Precision@10 vaut 7,20 %. Le temps moyen observé est d’environ 0,054 seconde "
    "par requête après mise en cache."
)
paragraph(
    "La forme reste sensible aux problèmes de segmentation, aux objets partiellement "
    "masqués, aux contours multiples et aux images dont le fond partage une forte "
    "partie des couleurs de l’objet. Ces limites sont documentées plutôt que cachées."
)

# PAGE 8
page_break()
heading("6. Contribution de Lina Moussaoui")
heading("6.1 Extraction Couleur", level=2)
paragraph(
    "Lina Moussaoui convertit les images préparées de BGR vers HSV. Le canal "
    "teinte utilise 8 bacs sur 180 niveaux, tandis que saturation et valeur "
    "utilisent 8 bacs sur 256 niveaux. L’histogramme 3D contient donc 512 cases."
)
paragraph(
    "Après calcul par OpenCV, l’histogramme est aplati et normalisé en norme L1 "
    "pour que la somme des valeurs soit égale à 1. Cette normalisation permet de "
    "comparer des images de tailles différentes."
)
heading("6.2 Expérience des métriques", level=2)
paragraph(
    "Quatre métriques ont été comparées sur les mêmes 510 requêtes et 8 634 "
    "références. Bhattacharyya atteint 19,61 % de Top-1, 32,75 % de Top-5 et "
    "40,98 % de Top-10. Intersection atteint respectivement 19,41 %, 31,76 % et "
    "38,43 %. Corrélation atteint 17,06 %, 27,45 % et 31,96 %. Chi-square atteint "
    "11,18 %, 20,78 % et 26,47 %."
)
paragraph(
    "Bhattacharyya est retenue comme métrique principale. Elle retourne une "
    "distance de 0 pour deux histogrammes identiques et une valeur plus grande "
    "pour des distributions éloignées. Cette interprétation est simple, cohérente "
    "avec le classement croissant et adaptée aux histogrammes normalisés."
)
heading("6.3 Résultats du classement", level=2)
paragraph(
    "Le module de classement associe chaque score à l’identifiant de l’image. "
    "Lorsque le score représente une distance, il trie les valeurs par ordre "
    "croissant. Lorsque le score représente une similarité, il trie par ordre "
    "décroissant. Les égalités sont conservées dans leur ordre initial."
)
paragraph(
    "Le résultat est limité à K éléments. Le nombre K peut être supérieur au "
    "nombre de références disponibles : le moteur retourne simplement toutes les "
    "références utilisables."
)
heading("6.4 Interface React et API", level=2)
paragraph(
    "Lina développe l’interface React pour permettre la sélection locale d’une "
    "image, le choix Couleur ou Forme, la configuration de K et le lancement de "
    "la recherche. L’interface affiche l’aperçu de la requête, les résultats "
    "classés, les noms de fichiers, les scores et le temps d’exécution."
)
paragraph(
    "FastAPI reçoit l’image sous forme multipart, la décode, charge les références "
    "de data/reference, appelle retrieve_images et renvoie les chemins accessibles "
    "des résultats. React affiche ces chemins dans une galerie responsive."
)
heading("6.5 Intégration et tests", level=2)
paragraph(
    "Lina connecte le chargeur, le prétraitement, les descripteurs Couleur et "
    "Shape, le cache, les mesures de similarité, le classement et l’affichage. "
    "Les tests end-to-end vérifient les deux modes sur des images synthétiques."
)

# PAGE 9
page_break()
heading("7. Évaluation, intégration et validation")
heading("7.1 Résultats réels comparés", level=2)
paragraph(
    "Sur les 510 requêtes Caltech-101, la méthode Color avec Bhattacharyya obtient "
    "19,61 % de Top-1, 32,75 % de Top-5 et 40,98 % de Top-10. Le mode Color avec "
    "Intersection obtient des valeurs légèrement inférieures sur tous les seuils."
)
paragraph(
    "La corrélation obtient 17,06 % de Top-1, 27,45 % de Top-5 et 31,96 % de "
    "Top-10. Chi-square obtient 11,18 %, 20,78 % et 26,47 %. Le mode Shape atteint "
    "11,96 %, 21,76 % et 27,45 %. Le descripteur Color de Bhattacharyya est donc "
    "celui qui obtient les meilleurs résultats sur ce split."
)
heading("7.2 Analyse des performances", level=2)
paragraph(
    "Le temps moyen observé est de 0,077 seconde pour Bhattacharyya, 0,060 seconde "
    "pour Intersection, 0,102 seconde pour Corrélation, 0,114 seconde pour "
    "Chi-square et 0,054 seconde pour Shape. Ces durées sont des mesures locales "
    "des requêtes après construction des descripteurs de référence. Elles ne "
    "mesurent pas le temps initial de cache."
)
paragraph(
    "La comparaison montre que Shape est légèrement plus rapide en moyenne sur "
    "cet environnement, mais obtient une pertinence plus faible que les meilleures "
    "méthodes Couleur. Cette conclusion ne signifie pas que la forme est inutile : "
    "elle peut être plus adaptée à des images dont la structure géométrique est "
    "plus stable que la distribution des couleurs."
)
heading("7.3 Intégration React / FastAPI", level=2)
paragraph(
    "Le frontend React fonctionne sur le port 5173. Le backend FastAPI fonctionne "
    "sur le port 8000. Après sélection d’une image, React construit une requête "
    "multipart et l’envoie à l’API. Celle-ci valide le mode, charge les références "
    "et retourne les résultats sérialisés."
)
paragraph(
    "Chaque résultat contient un rang, l’identifiant relatif, le nom de fichier, "
    "le score et une URL permettant de charger l’image depuis le backend. L’interface "
    "affiche les cartes, les scores et le temps global de la requête."
)
heading("7.4 Validation logicielle", level=2)
paragraph(
    "La suite pytest contient 82 tests. Ils couvrent le chargement, le "
    "prétraitement, les histogrammes, les métriques, le cache, le ranking, les "
    "formes, l’évaluation et les workflows complets. Le build React est également "
    "réussi. Les status HTTP de React et FastAPI ont été vérifiés et une recherche "
    "réelle a retourné des résultats."
)

# PAGE 10
page_break()
heading("8. Résultats, limites et conclusion")
heading("8.1 Synthèse des responsabilités", level=2)
paragraph(
    "Nisrine Amroug réalise les données, le prétraitement et le cache. Khadija "
    "Jouichat réalise la recherche par forme, la détection du contour, le "
    "descripteur Fourier, la distance et l’évaluation. Lina Moussaoui réalise "
    "l’extraction Couleur, l’expérience des métriques, le ranking, l’intégration "
    "React/FastAPI et les tests end-to-end."
)
heading("8.2 Limites du système", level=2)
paragraph(
    "La couleur peut confondre des objets dont les distributions de teintes sont "
    "similaires. Elle est sensible aux variations d’éclairage, aux filtres "
    "colorimétriques et aux arrière-plans dominants. Elle ne décrit pas la "
    "géométrie ou la disposition des objets."
)
paragraph(
    "La forme dépend de la segmentation. Un fond complexe peut produire un "
    "contour incorrect. Les objets avec de multiples parties, les zones "
    "occluses ou les contours très proches du fond peuvent réduire la pertinence."
)
paragraph(
    "La recherche est exhaustive et doit comparer chaque requête à 8 634 "
    "références. Cette approche est adaptée au dataset initial mais deviendrait "
    "coûteuse sur une très grande collection sans index ou pré-filtrage."
)
heading("8.3 Perspectives", level=2)
paragraph(
    "Plusieurs améliorations sont possibles. Pour la Couleur, un histogramme "
    "pondéré par saturation ou une comparaison par régions pourrait réduire les "
    "confusions. Pour la Forme, une segmentation plus robuste ou une combinaison "
    "avec les contours internes pourrait améliorer les résultats."
)
paragraph(
    "Sur l’application, une comparaison directe entre les scores des deux modes "
    "et une fonction de recherche hybride pourraient être ajoutées. L’évaluation "
    "pourrait aussi afficher des exemples positifs, des erreurs représentatives "
    "et des temps plus nombreux afin de faciliter l’interprétation."
)
heading("8.4 Conclusion", level=2)
paragraph(
    "Le projet satisfait les objectifs du cahier des charges : les deux modes "
    "Color et Shape sont intégrés, les descripteurs sont normalisés, les références "
    "sont mises en cache, les scores sont triés, le Top-K est retourné et les "
    "résultats sont présentés dans une interface. Les métriques, les limites et "
    "les temps d’exécution sont documentés."
)
paragraph(
    "L’évaluation réelle montre que Bhattacharyya est la meilleure des quatre "
    "métriques Color testées sur ce dataset. Le mode Shape reste utile comme "
    "comparaison explicable, même si sa pertinence est plus faible. Le système "
    "est complet, reproductible, testé et démontrable localement."
)

heading("Références")
paragraph("Document de spécification du projet : Image Search by Visual Similarity.")
paragraph("Documentation officielle OpenCV : transformations couleur, histogrammes, seuils et contours.")
paragraph("Documentation NumPy, pytest, FastAPI, React et Vite.")
paragraph("Dataset Caltech-101 utilisé pour l’évaluation.")
paragraph("Code du dépôt : src/image_search, scripts, tests, web.")

doc.core_properties.title = "Rapport — Image Search by Visual Similarity"
doc.core_properties.subject = "CBIR — Couleur, Forme, Interface et Évaluation"
doc.core_properties.author = "Nisrine Amroug, Khadija Jouichat, Lina Moussaoui"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUTPUT)
print(OUTPUT)
