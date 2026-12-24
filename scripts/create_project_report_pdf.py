"""Generate the narrative ten-page PDF report without tables or bullet lists."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "Rapport_Projet_Image_Search_10_Pages.pdf"

NAVY = colors.HexColor("#1F3557")
BLUE = colors.HexColor("#315A86")
DARK = colors.HexColor("#202A3A")
GRAY = colors.HexColor("#667085")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    "Narrative",
    parent=styles["Normal"],
    fontName="Times-Roman",
    fontSize=9.7,
    leading=12,
    textColor=DARK,
    spaceAfter=7,
))
styles.add(ParagraphStyle(
    "Chapter",
    parent=styles["Heading1"],
    fontName="Times-Bold",
    fontSize=17,
    leading=20,
    textColor=NAVY,
    spaceBefore=3,
    spaceAfter=7,
))
styles.add(ParagraphStyle(
    "Section",
    parent=styles["Heading2"],
    fontName="Times-Bold",
    fontSize=12,
    leading=14,
    textColor=BLUE,
    spaceBefore=5,
    spaceAfter=5,
))
styles.add(ParagraphStyle(
    "CoverTitle",
    parent=styles["Title"],
    fontName="Times-Bold",
    fontSize=29,
    leading=34,
    alignment=TA_CENTER,
    textColor=NAVY,
))
styles.add(ParagraphStyle(
    "CoverSubtitle",
    parent=styles["Normal"],
    fontName="Times-Roman",
    fontSize=15,
    leading=18,
    alignment=TA_CENTER,
    textColor=BLUE,
))
styles.add(ParagraphStyle(
    "CoverText",
    parent=styles["Normal"],
    fontName="Times-Roman",
    fontSize=11,
    alignment=TA_CENTER,
    textColor=GRAY,
))


def P(text, style="Narrative"):
    return Paragraph(text, styles[style])


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColor(GRAY)
    canvas.drawRightString(A4[0] - 1.7 * cm, A4[1] - 1.1 * cm,
                           "Image Search by Visual Similarity")
    canvas.drawCentredString(
        A4[0] / 2,
        0.7 * cm,
        f"Projet académique — 2026–2027  |  {doc.page}",
    )
    canvas.restoreState()


doc = BaseDocTemplate(
    str(OUTPUT),
    pagesize=A4,
    rightMargin=1.65 * cm,
    leftMargin=1.65 * cm,
    topMargin=1.55 * cm,
    bottomMargin=1.45 * cm,
)
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=header_footer)])

story = []

# PAGE 1
story += [
    Spacer(1, 2.2 * cm),
    P("Classe 5IAD, groupe 1", "CoverText"),
    Spacer(1, 0.25 * cm),
    P("<b>Module : Vision par ordinateur</b>", "CoverText"),
    Spacer(1, 1.2 * cm),
    P("RAPPORT DE PROJET", "CoverTitle"),
    P("Image Search by Visual Similarity", "CoverSubtitle"),
    Spacer(1, 0.35 * cm),
    P("Recherche locale d’images par couleur et par forme", "CoverText"),
    Spacer(1, 1.5 * cm),
    P("<b>Réalisé par :</b><br/>Nisrine Amroug<br/>Khadija Jouichat<br/>Lina Moussaoui",
      "CoverText"),
    Spacer(1, 1.1 * cm),
    P("<b>Décembre 2026</b>", "CoverText"),
    PageBreak(),
]

# PAGE 2
story += [
    P("Résumé", "Chapter"),
]
paragraphs = [
    "Ce projet développe un système local de recherche d’images par contenu visuel, connu sous l’expression Content-Based Image Retrieval ou CBIR. L’utilisateur sélectionne une image requête au format JPG, JPEG ou PNG, choisit la recherche par Couleur ou par Forme, puis indique le nombre de résultats K. Le système compare ensuite la requête à une collection locale de références et affiche une galerie ordonnée. La recherche ne repose ni sur les noms de fichiers ni sur des annotations textuelles : elle utilise exclusivement des propriétés visuelles calculées à partir des pixels.",
    "Dans la branche Couleur, chaque image est convertie en HSV. Un histogramme 3D normalisé de taille 8×8×8 est calculé pour représenter la distribution des teintes, saturations et valeurs. Quatre métriques ont été étudiées : distance de Bhattacharyya, intersection d’histogrammes, corrélation et Chi-square. Bhattacharyya a été retenue comme métrique principale parce qu’elle fournit une distance régulière pour des histogrammes normalisés.",
    "Dans la branche Forme, une segmentation estime le fond de l’image, puis extrait le contour principal. Les coordonnées du contour sont rééchantillonnées et transformées en descripteur par les premières harmoniques Fourier. Une distance Euclidienne standardisée est ensuite appliquée aux descripteurs normalisés.",
    "L’évaluation a été réalisée sur un split Caltech-101 contenant 510 images requêtes et 8 634 images de référence réparties dans 102 catégories. Bhattacharyya atteint 19,61 % de Top-1, 32,75 % de Top-5 et 40,98 % de Top-10. Le mode Shape atteint 11,96 %, 21,76 % et 27,45 % aux mêmes seuils. Aucun descripteur n’est manquant.",
    "Sommaire",
]
for i, text in enumerate(paragraphs):
    if i == len(paragraphs) - 1:
        story.append(P(text, "Chapter"))
    else:
        story.append(P(text))
for item in [
    "1. Introduction et objectifs",
    "2. Périmètre et architecture du système",
    "3. Dataset, prétraitement et gouvernance",
    "4. Contribution de Nisrine Amroug",
    "5. Contribution de Khadija Jouichat",
    "6. Contribution de Lina Moussaoui",
    "7. Évaluation, intégration et interface",
    "8. Résultats, limites et conclusion",
]:
    story.append(P(item))
story.append(PageBreak())

# Page 3
story += [P("1. Introduction et objectifs", "Chapter"), P("1.1 Contexte", "Section")]
story += [
    P("Le développement des collections numériques rend insuffisante une recherche fondée uniquement sur des mots-clés ou des annotations. Dans de nombreux cas, l’utilisateur ne possède pas la description exacte de l’objet recherché, ou l’image ne contient aucun label fiable. Une recherche fondée sur les propriétés visuelles permet alors de retrouver des images proches à partir du contenu réel de l’image elle-même."),
    P("Le projet traite ce besoin dans un cadre académique limité aux méthodes classiques de vision par ordinateur. Il n’utilise pas d’embedding issu d’un réseau profond, de reconnaissance faciale ou de classification supervisée globale. Les méthodes choisies restent explicables : l’histogramme décrit la distribution des couleurs, tandis que le contour décrit la géométrie visible."),
    P("1.2 Problème traité", "Section"),
    P("Le problème consiste à représenter chaque image par un vecteur numérique fini, à comparer la requête à toutes les références compatibles, à interpréter correctement les scores produits, puis à retourner les K meilleurs résultats. Pour la Couleur, une plus petite distance signifie une distribution plus proche. Pour la Forme, l’Euclidienne standardisée joue le même rôle."),
    P("1.3 Objectifs spécifiques", "Section"),
    P("Les objectifs sont de préparer un dataset local reproductible, d’appliquer un prétraitement identique aux requêtes et aux références, d’extraire un descripteur Couleur normalisé, d’expérimenter plusieurs métriques, d’extraire un descripteur Shape, de calculer les scores, de réaliser le classement Top-K et d’afficher les résultats dans une interface."),
    P("1.4 Critères de réussite", "Section"),
    P("Le système est considéré comme complet lorsque les images JPG, JPEG et PNG peuvent être chargées, les références peuvent être indexées, les descripteurs peuvent être précalculés, les deux modes peuvent être exécutés de bout en bout, les Top-K sont correctement ordonnés, les noms et scores sont affichés, le temps d’exécution est présenté et les erreurs principales sont traitées sans arrêt brutal. Ces conditions sont vérifiées par les 82 tests du projet."),
    PageBreak(),
]

# Page 4
story += [
    P("2. Périmètre et architecture du système", "Chapter"),
    P("2.1 Périmètre réalisé", "Section"),
    P("Le produit final couvre toute la chaîne depuis la sélection d’une image jusqu’à l’affichage des correspondances. Il comprend un chargeur de données, un module de prétraitement, un extracteur Couleur HSV, un extracteur de forme, un moteur de cache, un moteur de similarité, un module de classement et une interface React. Le backend FastAPI relie l’interface aux fonctions Python."),
    P("2.2 Architecture logique", "Section"),
    P("Le workflow commence par l’import d’une image requête dans l’interface. L’API reçoit l’image, vérifie son format et la décode dans un tableau NumPy BGR. L’image est ensuite redimensionnée à une dimension maximale de 512 pixels sans modification du rapport hauteur/largeur."),
    P("Selon le mode choisi, l’image préparée est convertie en HSV pour la Couleur ou analysée pour produire un masque et un contour pour la Forme. Les descripteurs des références sont chargés depuis le cache ou calculés une fois pour la collection. Chaque descripteur de référence est comparé au descripteur requête afin de produire un score."),
    P("Les scores sont associés à l’identifiant relatif et au chemin de chaque image de référence. Le classement trie les distances par ordre croissant ou les similarités par ordre décroissant. Il sélectionne ensuite les K premiers éléments et renvoie les chemins nécessaires à l’affichage."),
    P("2.3 Principes d’intégration", "Section"),
    P("Tous les modules utilisent des paramètres identiques pour une requête et ses références. Les références ne sont pas chargées en mémoire pixels lors de l’indexation initiale : elles sont lues une à une lorsque les descripteurs doivent être construits. La recherche reste exhaustive sur le dataset initial."),
    P("2.4 Technologies employées", "Section"),
    P("Python 3.13 constitue le langage principal. OpenCV réalise les conversions HSV, les transformations morphologiques, les seuils et la détection des contours. NumPy permet le calcul des vecteurs et des histogrammes. FastAPI expose les services de recherche et React fournit l’interface interactive."),
    PageBreak(),
]

# PAGE 5
story += [
    P("3. Dataset, prétraitement et gouvernance", "Chapter"),
    P("3.1 Présentation du dataset", "Section"),
    P("Le système utilise le dataset Caltech-101. Après préparation, le split contient 510 images requêtes et 8 634 images de référence réparties dans 102 catégories. La séparation est déterministe : avec une graine fixée à 42, cinq images sont sélectionnées dans chaque catégorie pour former les requêtes, tandis que toutes les autres images constituent la collection de référence."),
    P("3.2 Prétraitement commun", "Section"),
    P("Toutes les images sont décodées en couleur BGR puis redimensionnées avec une limite maximale de 512 pixels. Le rapport hauteur/largeur est conservé. La branche Couleur convertit ensuite l’image en HSV. La branche Forme peut passer par une conversion en niveaux de gris pour le fallback Otsu."),
    P("3.3 Validation des données", "Section"),
    P("Le chargeur vérifie l’existence du dossier de référence, l’extension du fichier, la possibilité de décodage et les dimensions utiles de l’image. Une requête incorrecte produit une erreur explicite dans l’API et dans l’interface. Une référence illisible est ignorée avec avertissement afin qu’elle n’arrête pas la recherche entière."),
    P("3.4 Gouvernance du cache", "Section"),
    P("Les descripteurs sont associés aux identifiants relatifs des images et conservés dans des fichiers NumPy compressés. Chaque entrée contient le nom du descripteur, ses paramètres, les identifiants connus et les métadonnées du dataset. Lorsque les paramètres ou les fichiers changent, le cache devient invalide et les vecteurs sont recalculés."),
    P("Cette stratégie améliore les recherches successives et conserve une traçabilité minimale sur les paramètres utilisés. Les images sans contour exploitable sont signalées comme absentes plutôt qu’attribuées à un vecteur fictif."),
    PageBreak(),
]

# PAGE 6
story += [
    P("4. Contribution de Nisrine Amroug", "Chapter"),
    P("4.1 Rôle général", "Section"),
    P("Nisrine Amroug est responsable du socle de données. Son travail fournit les images validées, les représentations préparées et les descripteurs de référence réutilisables nécessaires aux branches Couleur et Forme."),
    P("4.2 Chargement du dataset", "Section"),
    P("Le module de données parcourt récursivement le dossier configuré, ignore les extensions non prises en charge et construit des ImageRecord contenant un identifiant relatif, le chemin physique et éventuellement le label issu du dossier parent. Cette organisation permet d’identifier les catégories pour l’évaluation sans modifier les noms de fichiers."),
    P("Le chargement de la requête vérifie strictement l’existence du chemin, l’extension autorisée et la possibilité de décodage. Pour les références, le chargement capture l’erreur et poursuit avec les autres fichiers."),
    P("4.3 Prétraitement commun", "Section"),
    P("Le module vérifie que les tableaux sont non vides, en BGR trois canaux et de type uint8. Il réduit ensuite les dimensions excédant 512 pixels tout en conservant le rapport hauteur/largeur. prepare_color_image transforme l’image en HSV, tandis que prepare_shape_image produit une représentation en niveaux de gris."),
    P("4.4 Cache des descripteurs", "Section"),
    P("FeatureCache stocke les vecteurs avec les identifiants associés. L’écriture utilise un fichier temporaire puis une substitution atomique afin d’éviter les fichiers incomplets. La lecture vérifie les dimensions, les valeurs finies, les identifiants connus et les métadonnées du dataset."),
    P("Cette cache améliore les recherches successives et permet à Lina et Khadija de réutiliser les mêmes références. Les tests vérifient le calcul initial, la réutilisation, le rafraîchissement après modification et l’extraction conjointe du prétraitement avec la mise en cache."),
    PageBreak(),
]

# PAGE 7
story += [
    P("5. Contribution de Khadija Jouichat", "Chapter"),
    P("5.1 Prétraitement de la forme", "Section"),
    P("Khadija développe les fonctions de préparation du fond, de détection des contours et de calcul du descripteur de forme. Le principe consiste à distinguer les pixels proches de la couleur dominante des bordures des pixels potentiellement constituant l’objet."),
    P("Dans cette méthode, l’image est transformée en LAB. Une bande représentant 5 % de chaque bordure est utilisée pour estimer la couleur médiane du fond. La distance LAB de chaque pixel à cette couleur est calculée, puis seuilée avec Otsu. Une fermeture morphologique réduit les petites irrégularités."),
    P("5.2 Sélection du contour", "Section"),
    P("Les contours externes sont détectés avec OpenCV. Le contour ayant la plus grande aire est retenu. Les contours dont la surface est inférieure à 0,2 % ou supérieure à 95 % de l’image sont considérés comme peu fiables. Dans ces cas, l’extracteur revient au seuil Otsu en niveaux de gris."),
    P("5.3 Descripteur Fourier", "Section"),
    P("Le contour est simplifié puis rééchantillonné sur 128 positions régulièrement espacées selon la longueur d’arc. Une transformée de Fourier calcule le spectre du signal complexe formé par les coordonnées x et y. Les magnitudes des harmoniques 1 à 16 sont conservées."),
    P("Le descripteur est normalisé par la norme du spectre non DC. Cette normalisation supprime les variations d’échelle. Les magnitudes rendent le descripteur indépendant du point de départ du contour, tandis que le rééchantillonnage réduit l’effet du nombre initial de points."),
    P("5.4 Distance et évaluation", "Section"),
    P("Les vecteurs de forme sont comparés par une distance Euclidienne standardisée. Chaque composante est divisée par son écart-type estimé sur les références. Une distance plus petite indique une forme plus proche."),
    P("Sur les 510 requêtes réelles, le mode Shape atteint 11,96 % de Top-1, 21,76 % de Top-5 et 27,45 % de Top-10. Sa Precision@5 vaut 8,59 % et sa Precision@10 vaut 7,20 %. Le temps moyen observé est d’environ 0,054 seconde par requête."),
    PageBreak(),
]

# PAGE 8
story += [
    P("6. Contribution de Lina Moussaoui", "Chapter"),
    P("6.1 Extraction Couleur", "Section"),
    P("Lina Moussaoui convertit les images préparées de BGR vers HSV. Le canal teinte utilise 8 bacs sur 180 niveaux, tandis que saturation et valeur utilisent 8 bacs sur 256 niveaux. L’histogramme 3D contient donc 512 cases."),
    P("Après calcul par OpenCV, l’histogramme est aplati et normalisé en norme L1 afin que la somme des valeurs soit égale à 1. Cette normalisation permet de comparer des images de tailles différentes."),
    P("6.2 Expérience des métriques", "Section"),
    P("Quatre métriques ont été comparées sur les mêmes 510 requêtes et 8 634 références. Bhattacharyya atteint 19,61 % de Top-1, 32,75 % de Top-5 et 40,98 % de Top-10. Intersection atteint respectivement 19,41 %, 31,76 % et 38,43 %. Corrélation atteint 17,06 %, 27,45 % et 31,96 %. Chi-square atteint 11,18 %, 20,78 % et 26,47 %."),
    P("Bhattacharyya est retenue comme métrique principale. Elle retourne une distance de 0 pour deux histogrammes identiques et une valeur plus grande pour des distributions éloignées. Cette interprétation est simple, cohérente avec le classement croissant et adaptée aux histogrammes normalisés."),
    P("6.3 Résultats du classement", "Section"),
    P("Le module de classement associe chaque score à l’identifiant de l’image. Lorsque le score représente une distance, il trie les valeurs par ordre croissant. Lorsque le score représente une similarité, il trie par ordre décroissant. Les égalités sont conservées dans leur ordre initial."),
    P("Le résultat est limité à K éléments. Le nombre K peut être supérieur au nombre de références disponibles : le moteur retourne simplement toutes les références utilisables."),
    P("6.4 Interface React et API", "Section"),
    P("Lina développe l’interface React pour permettre la sélection locale d’une image, le choix Couleur ou Forme, la configuration de K et le lancement de la recherche. L’interface affiche l’aperçu de la requête, les résultats classés, les noms de fichiers, les scores et le temps d’exécution."),
    P("FastAPI reçoit l’image sous forme multipart, la décode, charge les références de data/reference, appelle retrieve_images et renvoie les chemins accessibles des résultats."),
    P("6.5 Intégration et tests", "Section"),
    P("Lina connecte le chargeur, le prétraitement, les descripteurs Couleur et Shape, le cache, les mesures de similarité, le classement et l’affichage. Les tests end-to-end vérifient les deux modes."),
    PageBreak(),
]

# PAGE 9
story += [
    P("7. Évaluation, intégration et validation", "Chapter"),
    P("7.1 Résultats réels comparés", "Section"),
    P("Sur les 510 requêtes Caltech-101, la méthode Color avec Bhattacharyya obtient 19,61 % de Top-1, 32,75 % de Top-5 et 40,98 % de Top-10. Le mode Color avec Intersection obtient des valeurs légèrement inférieures sur tous les seuils."),
    P("La corrélation obtient 17,06 % de Top-1, 27,45 % de Top-5 et 31,96 % de Top-10. Chi-square obtient 11,18 %, 20,78 % et 26,47 %. Le mode Shape atteint 11,96 %, 21,76 % et 27,45 %. Le descripteur Color de Bhattacharyya est donc celui qui obtient les meilleurs résultats sur ce split."),
    P("7.2 Analyse des performances", "Section"),
    P("Le temps moyen observé est de 0,077 seconde pour Bhattacharyya, 0,060 seconde pour Intersection, 0,102 seconde pour Corrélation, 0,114 seconde pour Chi-square et 0,054 seconde pour Shape. Ces durées sont des mesures locales des requêtes après construction des descripteurs de référence."),
    P("Shape est légèrement plus rapide en moyenne dans cet environnement, mais obtient une pertinence plus faible que les meilleures méthodes Couleur. Cette conclusion ne signifie pas que la forme est inutile : elle peut être plus adaptée à des images dont la structure géométrique est plus stable que la distribution des couleurs."),
    P("7.3 Intégration React / FastAPI", "Section"),
    P("Le frontend React fonctionne sur le port 5173. Le backend FastAPI fonctionne sur le port 8000. Après sélection d’une image, React construit une requête multipart et l’envoie à l’API. Celle-ci valide le mode, charge les références et retourne les résultats sérialisés."),
    P("Chaque résultat contient un rang, l’identifiant relatif, le nom de fichier, le score et une URL permettant de charger l’image depuis le backend. L’interface affiche les cartes, les scores et le temps global de la requête."),
    P("7.4 Validation logicielle", "Section"),
    P("La suite pytest contient 82 tests. Ils couvrent le chargement, le prétraitement, les histogrammes, les métriques, le cache, le ranking, les formes, l’évaluation et les workflows complets. Le build React est réussi. Les status HTTP de React et FastAPI ont été vérifiés et une recherche réelle a retourné des résultats."),
    PageBreak(),
]

# PAGE 10
story += [
    P("8. Résultats, limites et conclusion", "Chapter"),
    P("8.1 Synthèse des responsabilités", "Section"),
    P("Nisrine Amroug réalise les données, le prétraitement et le cache. Khadija Jouichat réalise la recherche par forme, la détection du contour, le descripteur Fourier, la distance et l’évaluation. Lina Moussaoui réalise l’extraction Couleur, l’expérience des métriques, le ranking, l’intégration React/FastAPI et les tests end-to-end."),
    P("8.2 Limites du système", "Section"),
    P("La couleur peut confondre des objets dont les distributions de teintes sont similaires. Elle est sensible aux variations d’éclairage, aux filtres colorimétriques et aux arrière-plans dominants. La forme dépend de la segmentation. Un fond complexe peut produire un contour incorrect. Les objets avec plusieurs parties, les zones occluses ou les contours proches du fond peuvent réduire la pertinence."),
    P("La recherche est exhaustive et doit comparer chaque requête à 8 634 références. Cette approche est adaptée au dataset initial mais deviendrait coûteuse sur une très grande collection sans index ou pré-filtrage."),
    P("8.3 Perspectives", "Section"),
    P("Plusieurs améliorations sont possibles. Pour la Couleur, un histogramme pondéré par saturation ou une comparaison par régions pourrait réduire les confusions. Pour la Forme, une segmentation plus robuste ou une combinaison avec les contours internes pourrait améliorer les résultats."),
    P("Sur l’application, une comparaison directe entre les scores des deux modes et une fonction de recherche hybride pourraient être ajoutées. L’évaluation pourrait aussi afficher des exemples positifs, des erreurs représentatives et des temps plus nombreux."),
    P("8.4 Conclusion", "Section"),
    P("Le projet satisfait les objectifs du cahier des charges : les deux modes Color et Shape sont intégrés, les descripteurs sont normalisés, les références sont mises en cache, les scores sont triés, le Top-K est retourné et les résultats sont présentés dans une interface. Les métriques, les limites et les temps d’exécution sont documentés."),
    P("L’évaluation réelle montre que Bhattacharyya est la meilleure des quatre métriques Couleur testées sur ce dataset. Le mode Shape reste utile comme comparaison explicable, même si sa pertinence est plus faible. Le système est complet, reproductible, testé et démontrable localement."),
    P("Références", "Chapter"),
    P("Document de spécification du projet : Image Search by Visual Similarity."),
    P("Documentation officielle OpenCV : transformations couleur, histogrammes, seuils et contours."),
    P("Documentation NumPy, pytest, FastAPI, React et Vite."),
    P("Dataset Caltech-101 utilisé pour l’évaluation."),
    P("Code du dépôt : src/image_search, scripts, tests, web."),
]

doc.build(story)
print(OUTPUT)
