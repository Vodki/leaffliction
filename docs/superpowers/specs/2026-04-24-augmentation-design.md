# Design — Augmentation.py

## Objectif

Augmenter un dataset déséquilibré de classification de maladies foliaires.
Deux modes : image unique (affichage + sauvegarde) et batch (équilibrage automatique du dataset).

## Usage

```bash
# Mode image unique
./Augmentation.py <image_path>

# Mode batch
./Augmentation.py <directory>
```

## Architecture

Un seul fichier `Augmentation.py`. Structure :

```
apply_flip(img)               → np.ndarray
apply_rotate(img)             → np.ndarray
apply_crop(img)               → np.ndarray
apply_distortion(img)         → np.ndarray
apply_blur(img)               → np.ndarray
apply_contrast(img)           → np.ndarray

augment_image(path)           → dict[str, np.ndarray]
display_augmentations(orig, augmented)   → None
save_augmentations(path, augmented)      → None
balance_directory(directory)             → None
main()
```

## Les 6 transformations

| Nom | Implémentation | Détail |
|---|---|---|
| **Flip** | `cv2.flip(img, 1)` | Flip horizontal |
| **Rotate** | `cv2.getRotationMatrix2D` | Rotation 45°, fond noir |
| **Crop** | Slice NumPy + `cv2.resize` | Recadrage centré à 80%, redimensionné aux dims originales |
| **Distortion** | `cv2.remap` + formule radiale | Barrel distortion (k=0.3) |
| **Blur** | `cv2.GaussianBlur(img, (15, 15), 0)` | Flou gaussien |
| **Contrast** | `cv2.convertScaleAbs(img, alpha=1.5, beta=30)` | Augmente contraste et luminosité |

## Mode image unique

**Entrée :** chemin vers un fichier image valide.

**Traitement :**
1. Charger l'image avec `cv2.imread` (BGR → RGB pour matplotlib)
2. Appliquer les 6 transforms → dict `{"Flip": arr, "Rotate": arr, ...}`
3. Afficher dans matplotlib (layout 2×4, 7 images + 1 case vide)
4. Sauvegarder les 6 fichiers dans le même répertoire que l'original

**Layout d'affichage :**
```
┌──────────┬──────────┬──────────┬──────────┐
│ Original │  Flip    │  Rotate  │   Crop   │
├──────────┼──────────┼──────────┼──────────┤
│Distortion│   Blur   │ Contrast │  (vide)  │
└──────────┴──────────┴──────────┴──────────┘
```

**Fichiers sauvegardés** (même dossier, extension préservée) :
```
image (1)_Flip.JPG
image (1)_Rotate.JPG
image (1)_Crop.JPG
image (1)_Distortion.JPG
image (1)_Blur.JPG
image (1)_Contrast.JPG
```

## Mode batch (équilibrage)

**Entrée :** chemin vers un répertoire contenant des sous-dossiers de classes.

**Algorithme :**
1. Compter les images dans chaque sous-dossier — seuls les fichiers dont le nom ne contient **aucun des suffixes** (`_Flip`, `_Rotate`, `_Crop`, `_Distortion`, `_Blur`, `_Contrast`) sont comptés comme originaux
2. `target = max(counts.values())` — la classe la plus grande définit la cible
3. Pour chaque classe avec `count < target` :
   - Calculer le déficit : `needed = target - count`
   - Tirer des images aléatoirement (avec remise si nécessaire) dans la classe
   - Appliquer une transform choisie en rotation (Flip → Rotate → Crop → Distortion → Blur → Contrast → Flip → ...)
   - Sauvegarder avec le suffixe correspondant
4. Log console par classe :
   ```
   Apple_rust:    275 → 1647 (ajout de 1372 images)
   Apple_healthy: 1647 → OK
   ```

**Pas d'affichage matplotlib** en mode batch.

## Contraintes

- Passe `flake8` sans erreur
- Dépendances : `opencv-python`, `numpy`, `matplotlib` (+ stdlib `os`, `sys`, `random`)
- Détection du mode (image/batch) par `os.path.isfile` vs `os.path.isdir`
- Extension du fichier original préservée dans les fichiers augmentés
- Compatibilité avec n'importe quelle structure `{Plante}_{Maladie}/`
