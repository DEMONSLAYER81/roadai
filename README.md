# Démonstration « Voiture ou pas voiture ? » (Streamlit)

Petite application web qui charge le modèle entraîné dans le notebook v4 et donne, pour une image,
une prédiction du type « Image → Voiture (92 %) ». Elle fonctionne sur votre PC, sans internet
une fois installée, sans KITTI et sans réentraînement.

Contenu du dossier : `app.py` (l'application), `requirements.txt` (les bibliothèques),
`.streamlit/config.toml` (réglages), ce fichier.

## Étape 1 – Noter les versions utilisées dans Colab (une seule fois)

Le modèle doit être rechargé avec les mêmes versions de scikit-learn et de NumPy que celles de Colab.
Dans Colab, ajoutez une cellule de code, collez ces lignes et exécutez-la :

```python
import sys, sklearn, numpy, skimage, cv2, joblib
print("Python", sys.version.split()[0])
print("scikit-learn==" + sklearn.__version__)
print("numpy==" + numpy.__version__)
print("scikit-image", skimage.__version__, "| opencv", cv2.__version__, "| joblib", joblib.__version__)
```

Dans `requirements.txt`, remplacez les lignes `scikit-learn` et `numpy` par les deux lignes affichées
(par exemple `scikit-learn==1.6.1` et `numpy==2.0.2`).

## Étape 2 – Récupérer le modèle

Dans Google Drive : *Mon Drive → KITTI → modele_binaire_v4.joblib* → clic droit → *Télécharger*.
Placez ce fichier **dans le même dossier que `app.py`**.

## Étape 3 – Installer (une seule fois)

1. Ouvrez le dossier dans l'Explorateur Windows, cliquez dans la barre d'adresse, tapez `cmd`, puis Entrée.
   Une fenêtre noire (invite de commandes) s'ouvre dans ce dossier.
2. Tapez ces commandes, une par une :

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

La première crée un environnement Python propre au projet, la deuxième l'active (le début de ligne
affiche alors `(venv)`), la troisième installe les bibliothèques (quelques minutes).

## Étape 4 – Lancer l'application

```
venv\Scripts\activate
streamlit run app.py
```

Le navigateur s'ouvre sur l'application (adresse `http://localhost:8501`). Pour l'arrêter :
fermez l'onglet, puis faites `Ctrl + C` dans la fenêtre noire. Les fois suivantes, seule l'étape 4
est nécessaire.

## Utilisation

- Chargez une ou plusieurs images : chacune s'affiche avec la prédiction, les probabilités et
  l'imagette 64 × 64 que reçoit réellement le modèle.
- En dessous du seuil de confiance (60 % par défaut, réglable à gauche), la prédiction est marquée
  « incertain ».
- L'image doit montrer **un seul objet bien cadré**. Le modèle a été entraîné sur la caméra de KITTI :
  pour la démonstration, privilégiez des objets découpés dans `kitti/testing/image_2`.

## En cas de problème

| Message | Solution |
| --- | --- |
| `'python' n'est pas reconnu` | Remplacez `python` par `py` dans les commandes |
| « Modèle introuvable » | Le fichier `modele_binaire_v4.joblib` n'est pas dans le même dossier que `app.py` |
| « Le modèle n'a pas pu être chargé » | Versions différentes de Colab : refaites l'étape 1, corrigez `requirements.txt`, puis relancez `pip install -r requirements.txt` |
| `pip install` échoue sur une version | La version de Python du PC est trop récente ou trop ancienne pour cette version de scikit-learn : installez la même version de Python que Colab (affichée à l'étape 1) |
