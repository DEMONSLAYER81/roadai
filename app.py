# -*- coding: utf-8 -*-
"""
Démonstration du classifieur « voiture / pas voiture » – Projet 3pH PACTE ML (HESTIM)
Lancement :  streamlit run app.py
Le fichier modele_binaire_v4.joblib doit se trouver dans le même dossier que ce script.
"""
import os
import sys

import cv2
import joblib
import numpy as np
import streamlit as st
from sklearn.base import BaseEstimator, TransformerMixin
from skimage.feature import hog, local_binary_pattern


# ---------------------------------------------------------------------------
# 1. Classes utilisées dans le modèle enregistré
#    Elles doivent exister sous le même nom que dans le notebook (module __main__),
#    sinon joblib ne peut pas recharger le modèle.
# ---------------------------------------------------------------------------
class Colonnes(BaseEstimator, TransformerMixin):
    # garde seulement certaines colonnes de la grande matrice (une famille de variables)
    def __init__(self, idx=None):
        self.idx = idx

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[:, self.idx]


class EchelleGlobale(BaseEstimator, TransformerMixin):
    # divise toutes les colonnes par un même nombre (utilisée avec l'ACP)
    def fit(self, X, y=None):
        self.s_ = X.std() + 1e-9
        return self

    def transform(self, X):
        return X / self.s_


_main = sys.modules["__main__"]
_main.Colonnes = Colonnes
_main.EchelleGlobale = EchelleGlobale


# ---------------------------------------------------------------------------
# 2. Préparation d'une image : exactement la même que dans le notebook
# ---------------------------------------------------------------------------
TAILLE = 64       # taille des imagettes
MARGE = 0.10      # marge de contexte autour de l'objet
TAILLE_PIX = 32   # taille des « pixels bruts »
NOMS = {0: "Pas voiture", 1: "Voiture"}


def carre(x1, y1, x2, y2):
    c = max(x2 - x1, y2 - y1) * (1 + MARGE)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return int(round(cx - c / 2)), int(round(cy - c / 2)), max(int(round(c)), 2)


def recadrer(img, x1, y1, x2, y2):
    a, b, s = carre(x1, y1, x2, y2)
    H, W = img.shape[:2]
    p = max(0, -a, -b, a + s - W, b + s - H)
    if p > 0:
        img = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)
        a += p
        b += p
    return cv2.resize(img[b:b + s, a:a + s], (TAILLE, TAILLE), interpolation=cv2.INTER_AREA)


def blocs(bgr, ratio):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    f_pix = cv2.resize(g, (TAILLE_PIX, TAILLE_PIX), interpolation=cv2.INTER_AREA).ravel() / 255.0
    f_hog = hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")
    f_hog2 = hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    f_col = np.concatenate([cv2.calcHist([hsv], [c], None, [16], [0, 180 if c == 0 else 256]).ravel()
                            for c in range(3)])
    f_col /= f_col.sum() + 1e-9
    lbp = local_binary_pattern(g, P=8, R=1, method="uniform")
    m = TAILLE // 2
    f_lbp = np.concatenate([np.histogram(lbp[i:i + m, j:j + m], bins=10, range=(0, 10), density=True)[0]
                            for i in (0, m) for j in (0, m)])
    f_forme = np.array([np.log(max(ratio, 1e-3))])
    return [f_pix, f_hog, f_hog2, f_col, f_lbp, f_forme]


def caracteristiques(bgr, ratio):
    return np.concatenate(blocs(bgr, ratio)).astype(np.float32)


def predire(modele, img_bgr):
    h, w = img_bgr.shape[:2]
    imagette = recadrer(img_bgr, 0, 0, w, h)          # carré + 10 % de marge, 64 x 64
    proba = modele.predict_proba(caracteristiques(imagette, h / w)[None])[0]
    return proba, imagette


# ---------------------------------------------------------------------------
# 3. Chargement du modèle
# ---------------------------------------------------------------------------
DOSSIER = os.path.dirname(os.path.abspath(__file__))
CHEMIN_MODELE = os.path.join(DOSSIER, "modele_binaire_v4.joblib")


@st.cache_resource
def charger(chemin):
    return joblib.load(chemin)


# ---------------------------------------------------------------------------
# 4. Interface
# ---------------------------------------------------------------------------
import base64

st.set_page_config(page_title="RoadAI – Voiture ou pas voiture ?", page_icon="🚗", layout="wide")
with open(os.path.join(DOSSIER, "style.css"), encoding="utf-8") as f_css:
    st.markdown(f"<style>{f_css.read()}</style>", unsafe_allow_html=True)

COULEURS = {"vert": "#3DDC97", "bleu": "#4F9BFF", "orange": "#FF9F43", "rouge": "#FF5A5F", "jaune": "#F2C230"}


def pct(x, dec=0):
    return f"{x * 100:.{dec}f}".replace(".", ",") + " %"


def en_base64(img_bgr, max_cote=900, fmt=".jpg"):
    h, w = img_bgr.shape[:2]
    e = min(1.0, max_cote / max(h, w))
    if e < 1:
        img_bgr = cv2.resize(img_bgr, (int(w * e), int(h * e)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(fmt, img_bgr)
    mime = "jpeg" if fmt == ".jpg" else "png"
    return f"data:image/{mime};base64," + base64.b64encode(buf).decode()


def lire(fichier):
    return cv2.imdecode(np.frombuffer(fichier.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)


def analyser(img, seuil):
    proba, imagette = predire(modele, img)
    k = int(np.argmax(proba))
    conf = float(proba[k])
    if conf < seuil:
        etat, texte = "orange", f"Incertain : {NOMS[k].lower()} ? {pct(conf)}"
    elif k == 1:
        etat, texte = "vert", f"Voiture {pct(conf)}"
    else:
        etat, texte = "bleu", f"Pas voiture {pct(conf)}"
    st.session_state["derniere"] = imagette
    return {"proba": proba, "k": k, "conf": conf, "incertain": conf < seuil, "etat": etat,
            "texte": texte, "imagette": imagette}


def cadre_html(img, r, seuil, verdict=None, imagette=True):
    c = COULEURS[r["etat"]]
    p_v, p_n = float(r["proba"][1]), float(r["proba"][0])
    coul_v = COULEURS["vert"] if r["k"] == 1 else "#5B6782"
    coul_n = COULEURS["bleu"] if r["k"] == 0 else "#5B6782"
    if r["incertain"]:
        coul_v = coul_n = "#5B6782"
        if r["k"] == 1:
            coul_v = COULEURS["orange"]
        else:
            coul_n = COULEURS["orange"]
    html = f"""
<div class="cadre" style="--etat:{c}">
  <div class="vue verrou">
    <img src="{en_base64(img)}" alt="Image analysée">
    <i class="c c1"></i><i class="c c2"></i><i class="c c3"></i><i class="c c4"></i>
    <span class="etiquette">{r['texte']}</span>
  </div>
  {f'<p class="verdict">{verdict}</p>' if verdict else ''}
  <div class="jauges">
    <div class="jauge"><span>Voiture</span><div class="piste"><div class="rempli" style="width:{p_v * 100:.1f}%;background:{coul_v}"></div><div class="seuil" style="left:{seuil * 100:.0f}%"></div></div><em>{pct(p_v, 1)}</em></div>
    <div class="jauge"><span>Pas voiture</span><div class="piste"><div class="rempli" style="width:{p_n * 100:.1f}%;background:{coul_n}"></div><div class="seuil" style="left:{seuil * 100:.0f}%"></div></div><em>{pct(p_n, 1)}</em></div>
  </div>
  <div class="legende-seuil">Trait blanc : seuil de confiance ({pct(seuil)}). En dessous, le système se déclare incertain.</div>
"""
    if imagette:
        html += f"""  <div class="imagette"><img src="{en_base64(r['imagette'], fmt='.png')}" alt="Imagette 64 × 64">
  <span>Ce que voit réellement le modèle : un carré de 64 × 64 pixels, avec 10 % de marge autour de l'objet.</span></div>
"""
    return html + "</div>"


def titre_zone(symbole, couleur, titre, texte):
    st.markdown(f"""<div class="titre-zone"><span class="pastille" style="background:{couleur}">{symbole}</span>
<h3>{titre}</h3></div><p class="zone-texte">{texte}</p>""", unsafe_allow_html=True)


# ---------- modèle ----------
if not os.path.exists(CHEMIN_MODELE):
    st.error("Modèle introuvable : copiez **modele_binaire_v4.joblib** (dossier KITTI de votre Google Drive) "
             "dans le même dossier que app.py, puis rechargez la page.")
    st.stop()
try:
    paquet = charger(CHEMIN_MODELE)
except Exception as e:
    st.error("Le modèle n'a pas pu être chargé. Vérifiez que scikit-learn 1.6.1 et NumPy 2.4.6 sont installés "
             "(voir LISEZMOI).")
    st.exception(e)
    st.stop()
modele = paquet["modele"]

# ---------- barre du haut ----------
col_nom, col_reglages = st.columns([5, 1], vertical_alignment="center")
with col_nom:
    st.markdown(f"""<div class="barre">
<svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true"><path d="M3 11V3h8M23 3h8v8M31 23v8h-8M11 31H3v-8" fill="none" stroke="#F2C230" stroke-width="3"/><rect x="10" y="14" width="14" height="9" rx="3" fill="#EEF1F5"/><rect x="12.5" y="11" width="9" height="5" rx="2" fill="#A3AEC2"/></svg>
<span class="nom">Road<b>AI</b></span>
<span class="etat-modele">Modèle prêt : {paquet.get('modele_nom', 'SVM')}</span></div>""", unsafe_allow_html=True)
with col_reglages:
    with st.popover("Réglages", use_container_width=True):
        seuil = st.slider("Seuil de confiance", 0.50, 0.95, 0.60, 0.05,
                          help="En dessous de ce seuil, le système affiche « incertain » au lieu d'affirmer.")
        voir_imagette = st.toggle("Montrer l'imagette vue par le modèle", value=True)

onglet_test, onglet_demo, onglet_comment, onglet_projet = st.tabs(
    ["Tester une image", "Démonstration", "Comment ça marche", "Le projet"])

# ---------- onglet 1 : tester ----------
ROUTE_SVG = """<svg class="route" viewBox="0 0 560 310" role="img" aria-label="Une caméra embarquée encadre une voiture et la reconnaît">
<defs><linearGradient id="ciel" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2B3A55"/><stop offset="1" stop-color="#1E2738"/></linearGradient></defs>
<rect width="560" height="310" fill="url(#ciel)"/>
<path d="M0 130 L80 112 L150 122 L220 104 L300 118 L380 100 L460 116 L560 106 L560 132 L0 132Z" fill="#1A2130"/>
<path d="M0 310 L238 130 L322 130 L560 310Z" fill="#2A3344"/>
<path d="M0 310 L238 130" stroke="#EEF1F5" stroke-width="3" opacity=".75"/><path d="M560 310 L322 130" stroke="#EEF1F5" stroke-width="3" opacity=".75"/>
<g fill="#F2C230"><path d="M277 138h6l1 12h-8z"/><path d="M275 164h10l2 18h-14z"/><path d="M272 204h16l3 28h-22z"/><path d="M268 258h24l4 46h-32z"/></g>
<g transform="translate(280 221) scale(1.45) translate(-280 -221)"><rect x="214" y="190" width="132" height="52" rx="12" fill="#3E4A64"/><path d="M234 192 L246 160 Q280 150 314 160 L326 192Z" fill="#56637F"/><path d="M244 189 L253 166 Q280 159 307 166 L316 189Z" fill="#26314A"/>
<rect x="222" y="204" width="26" height="9" rx="3" fill="#FF5A5F"/><rect x="312" y="204" width="26" height="9" rx="3" fill="#FF5A5F"/><rect x="266" y="214" width="28" height="9" rx="2" fill="#EEF1F5" opacity=".85"/>
<rect x="220" y="240" width="22" height="12" rx="3" fill="#141A25"/><rect x="318" y="240" width="22" height="12" rx="3" fill="#141A25"/></g>
<g fill="none" stroke="#3DDC97" stroke-width="4" stroke-linecap="square">
<path class="crochet" d="M168 158 V128 H198"/><path class="crochet" d="M362 128 H392 V158"/><path class="crochet" d="M392 254 V284 H362"/><path class="crochet" d="M198 284 H168 V254"/></g>
<g class="etiq"><rect x="168" y="90" width="128" height="30" rx="5" fill="#3DDC97"/><text x="180" y="111" font-family="Barlow Semi Condensed, Barlow, sans-serif" font-weight="700" font-size="18" fill="#1B2230">Voiture 94 %</text></g>
</svg>"""

with onglet_test:
    st.markdown(f"""<div class="heros"><div>
<h1>Voiture ou pas voiture ?</h1>
<p class="chapeau">Donnez une image d'objet routier : le modèle, entraîné sur 52 751 objets de rues filmées par une voiture
autonome (jeu KITTI), dit s'il s'agit d'une voiture, et avec quel degré de confiance.</p></div>
<div>{ROUTE_SVG}</div></div>""", unsafe_allow_html=True)

    gauche, droite = st.columns([1, 1.25], gap="large")
    with gauche:
        with st.container(key="zone_test_depot"):
            titre_zone("1", COULEURS["jaune"], "Choisir une image",
                       "Une image cadrée sur un seul objet : voiture, piéton, cycliste, panneau, camionnette…")
            fichier = st.file_uploader("Image à analyser", type=["png", "jpg", "jpeg", "bmp", "webp"],
                                       key="test", label_visibility="collapsed")
            st.markdown('<p class="conseil"><b>Conseil :</b> rognez l\'image au plus près de l\'objet, comme le '
                        'cadre d\'une détection. Le modèle classe un objet ; il ne le cherche pas dans une rue entière.</p>',
                        unsafe_allow_html=True)
    with droite:
        with st.container(key="zone_test_resultat"):
            titre_zone("2", COULEURS["jaune"], "Résultat", "La détection telle que la verrait le véhicule.")
            if fichier is None:
                st.markdown('<div class="vide">Le résultat apparaîtra ici, encadré comme sur l\'écran d\'une voiture autonome.</div>',
                            unsafe_allow_html=True)
            else:
                img = lire(fichier)
                if img is None:
                    st.error("Ce fichier n'est pas une image lisible. Choisissez un fichier PNG, JPG, BMP ou WEBP.")
                else:
                    r = analyser(img, seuil)
                    st.markdown(cadre_html(img, r, seuil, imagette=voir_imagette), unsafe_allow_html=True)

# ---------- onglet 2 : démonstration en 4 espaces ----------
ESPACES = [
    {"cle": "marche", "symbole": "✓", "couleur": COULEURS["vert"], "titre": "Voiture reconnue",
     "texte": "Une voiture proche de celles de KITTI est reconnue avec assurance.",
     "conseil": "Une voiture découpée dans <b>kitti/testing/image_2</b>, vue de dos ou de face, rognée au plus près."},
    {"cle": "rejet", "symbole": "✓", "couleur": COULEURS["bleu"], "titre": "Objet rejeté",
     "texte": "Piétons, cyclistes et décor sont bien rejetés : leur forme est très différente.",
     "conseil": "Un piéton ou un cycliste de KITTI testing, ou un morceau de décor (arbre, mur, poteau)."},
    {"cle": "doute", "symbole": "?", "couleur": COULEURS["orange"], "titre": "Le système doute",
     "texte": "Sous le seuil de confiance, le système prévient au lieu d'affirmer.",
     "conseil": "Une image ambiguë : voiture coupée ou vue de trois quarts, camionnette."},
    {"cle": "limite", "symbole": "!", "couleur": COULEURS["rouge"], "titre": "Les limites",
     "texte": "Une photo très différente de KITTI peut tromper le modèle.",
     "conseil": "Une photo d'internet : voiture de sport en gros plan, couleur vive, angle inhabituel."},
]


def verdict(cle, r, verite=None):
    p, s = pct(r["conf"]), pct(seuil)
    if cle == "marche":
        if r["k"] == 1 and not r["incertain"]:
            return "<b>Conforme.</b> La voiture est reconnue avec assurance."
        if r["incertain"]:
            return "<b>Le modèle hésite.</b> Essayez une voiture vue de dos ou de face, rognée au plus près."
        return "<b>Erreur.</b> Cette voiture est trop différente de celles de KITTI (angle, couleur, résolution ou cadrage)."
    if cle == "rejet":
        if r["k"] == 0 and not r["incertain"]:
            return "<b>Conforme.</b> L'objet est bien rejeté comme « pas voiture »."
        if r["incertain"]:
            return "<b>Le modèle hésite.</b> Sa forme rappelle un peu celle d'une voiture."
        return "<b>Erreur.</b> L'objet est pris pour une voiture : c'est fréquent avec les camionnettes, de forme proche."
    if cle == "doute":
        if r["incertain"]:
            return f"<b>Doute signalé.</b> Confiance de {p}, sous le seuil de {s} : le système prévient au lieu d'affirmer."
        return f"<b>Ici, le modèle est sûr de lui</b> ({p}). Pour montrer le doute, prenez une image plus ambiguë."
    juste = (r["k"] == 1) == (verite == "Une voiture")
    if not juste:
        return ("<b>Erreur révélatrice.</b> Le modèle a appris sur une seule caméra embarquée (KITTI) ; une photo "
                "très différente (angle, couleur, résolution, cadrage) le met en défaut.")
    if r["incertain"]:
        return f"<b>Bonne réponse, mais sans assurance</b> ({p}) : l'image sort de ce que le modèle connaît."
    return "<b>Bonne réponse cette fois.</b> La limite reste réelle sur d'autres photos très différentes de KITTI."


with onglet_demo:
    st.markdown("""<h2 style="margin:18px 0 2px">Quatre cas pour comprendre le modèle</h2>
<p class="zone-texte" style="max-width:52em">Chaque espace accueille une image. Les deux premiers montrent ce qui marche,
le troisième ce que fait le système quand il n'est pas sûr, le dernier ses limites.</p>""", unsafe_allow_html=True)
    for ligne in (ESPACES[:2], ESPACES[2:]):
        cols = st.columns(2, gap="large")
        for col, e in zip(cols, ligne):
            with col:
                with st.container(key=f"zone_demo_{e['cle']}"):
                    titre_zone(e["symbole"], e["couleur"], e["titre"], e["texte"])
                    verite = None
                    if e["cle"] == "limite":
                        verite = st.radio("Que montre réellement l'image ?", ["Une voiture", "Autre chose"],
                                          horizontal=True, key="verite_limite")
                    f_e = st.file_uploader(e["titre"], type=["png", "jpg", "jpeg", "bmp", "webp"],
                                           key=f"demo_{e['cle']}", label_visibility="collapsed")
                    if f_e is None:
                        st.markdown(f'<p class="conseil"><b>Image suggérée :</b> {e["conseil"]}</p>', unsafe_allow_html=True)
                    else:
                        img = lire(f_e)
                        if img is None:
                            st.error("Ce fichier n'est pas une image lisible. Choisissez un fichier PNG, JPG, BMP ou WEBP.")
                        else:
                            r = analyser(img, seuil)
                            st.markdown(cadre_html(img, r, seuil, verdict(e["cle"], r, verite), imagette=False),
                                        unsafe_allow_html=True)
        st.write("")

# ---------- onglet 3 : comment ça marche ----------
with onglet_comment:
    st.markdown("""<h2 style="margin:18px 0 2px">Du cliché à la décision, en quatre étapes</h2>
<div class="etapes">
<div class="etape"><div class="num">1</div><h4>Recadrer</h4><p>L'objet est placé dans un carré avec 10 % de marge, puis réduit à 64 × 64 pixels, comme toutes les imagettes d'entraînement.</p></div>
<div class="etape"><div class="num">2</div><h4>Décrire</h4><p>L'imagette devient 3 201 nombres : les contours (HOG), les couleurs, la texture (LBP), la forme du cadre et les pixels.</p></div>
<div class="etape"><div class="num">3</div><h4>Garder l'essentiel</h4><p>Seuls les 500 nombres les plus utiles, choisis par une Random Forest, sont conservés.</p></div>
<div class="etape"><div class="num">4</div><h4>Décider</h4><p>Un SVM à noyau RBF trace la frontière entre « voiture » et « pas voiture » et donne une probabilité.</p></div>
</div>""", unsafe_allow_html=True)
    gauche, droite = st.columns([1, 1.4], gap="large")
    with gauche:
        with st.container(key="zone_derniere"):
            titre_zone("◎", COULEURS["jaune"], "Dernière image analysée", "L'imagette réellement donnée au modèle.")
            if "derniere" in st.session_state:
                st.markdown(f'<div class="imagette"><img style="width:192px;height:192px" '
                            f'src="{en_base64(st.session_state["derniere"], fmt=".png")}" alt="Imagette 64 × 64"></div>',
                            unsafe_allow_html=True)
            else:
                st.markdown('<div class="vide">Testez une image pour la voir ici.</div>', unsafe_allow_html=True)
    with droite:
        with st.container(key="zone_pourquoi"):
            titre_zone("i", COULEURS["jaune"], "Pourquoi ces choix",
                       "Ils ont tous été comparés en validation croisée par trajet, sans jamais regarder le test.")
            st.markdown("""- **Pixels seuls : 0,73** de F1 macro ; avec le **HOG : 0,89** ; tout ensemble : **0,91**.
- **500 variables sur 2 177** font mieux que toutes : **0,93** avec le SVM RBF.
- **Déséquilibre** corrigé par sur-échantillonnage, en plus des zones de décor ajoutées aux données.
- **Seuil de confiance** à 60 % : avec deux classes, 50 % serait du pile ou face.""")

# ---------- onglet 4 : le projet ----------
VERSIONS = [("Version 1", 0.870, False, "k-NN"), ("Version 2", 0.886, False, "k-NN"),
            ("Version 3", 0.923, True, "SVM RBF"), ("Version 4", 0.928, True, "SVM RBF + 500 variables")]
with onglet_projet:
    st.markdown("""<h2 style="margin:18px 0 8px">Classification d'objets routiers par Machine Learning</h2>
<div class="chiffres">
<div class="chiffre"><strong>7 481</strong><span>scènes de rue du jeu KITTI</span></div>
<div class="chiffre"><strong>52 751</strong><span>imagettes préparées (objets et décor)</span></div>
<div class="chiffre"><strong>92,8 %</strong><span>de bonnes réponses sur 7 954 imagettes de test</span></div>
</div>""", unsafe_allow_html=True)
    barres = ""
    for nom, v, go, modele_v in VERSIONS:
        couleur = COULEURS["vert"] if go else COULEURS["rouge"]
        largeur = (v - 0.80) / 0.15 * 100
        barres += (f'<div class="version"><span>{nom}</span><div class="piste"><div class="rempli" '
                   f'style="width:{largeur:.1f}%;background:{couleur}"></div><div class="ligne90" style="left:66.7%"></div></div>'
                   f'<span class="val">{f"{v:.3f}".replace(".", ",")} <span class="{"go" if go else "nogo"}">'
                   f'{"GO" if go else "NO-GO"}</span></span></div>')
    gauche, droite = st.columns([1.3, 1], gap="large")
    with gauche:
        with st.container(key="zone_versions"):
            titre_zone("↗", COULEURS["jaune"], "Quatre versions jusqu'au GO",
                       "Accuracy sur le test du modèle retenu par chaque version (échelle de 0,80 à 0,95). Trait jaune : seuil de 0,90.")
            st.markdown(f'<div class="versions">{barres}</div>', unsafe_allow_html=True)
            st.markdown('<p class="note">Chaque version corrige ce que l\'analyse des erreurs de la précédente a révélé : '
                        'décor ajouté, nouvelles variables, choix du modèle par validation croisée, sélection de variables.</p>',
                        unsafe_allow_html=True)
    with droite:
        with st.container(key="zone_bilan"):
            titre_zone("✓", COULEURS["vert"], "Ce qui marche", "Taux de bonne classification sur le test.")
            st.markdown("""- Piétons : **99,7 %** ; cyclistes : **98,5 %**
- Décor : **96,8 %** à **99,4 %**
- Voitures : **94,0 %** (88,7 % pour les plus difficiles)""")
            titre_zone("!", COULEURS["rouge"], "Limites connues", "")
            st.markdown("""- Camionnettes : **48,5 %** seulement, forme très proche d'une voiture
- Photos très différentes de KITTI : erreurs fréquentes
- L'image doit être cadrée sur un seul objet
- Panneaux et feux rares dans les données d'apprentissage""")
    st.markdown('<div class="pied">Projet 3pH PACTE ML, HESTIM, 4e année. Données : KITTI 2D Object Detection '
                '(Karlsruhe Institute of Technology et Toyota Technological Institute at Chicago, licence CC BY-NC-SA 3.0).</div>',
                unsafe_allow_html=True)
