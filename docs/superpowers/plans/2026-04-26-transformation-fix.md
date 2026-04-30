# Transformation.py Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Corriger `Transformation.py` pour que ses 6 sorties visuelles correspondent aux Figures IV.1–IV.7 du sujet PDF.

**Architecture:** Un seul fichier `Transformation.py`. Le pipeline plantCV crée masque + visualisations depuis une image BGR. La fonction `_build_mask` retourne (mask, blur) où blur est l'image affichée dans le panneau "Gaussian blur". Deux problèmes actuels : (1) le masque est rempli plein (perte des taches de maladie), (2) le blur affiché est un grayscale sans intérêt au lieu du résultat plantCV.

**Tech Stack:** Python 3, plantCV 4.11, OpenCV 4.x, matplotlib, flake8

---

## Analyse des problèmes vs sujet

| Figure | Attendu (PDF) | Actuel | Cause |
|---|---|---|---|
| IV.2 Gaussian blur | Très contrasté : feuille blanche, fond + taches noirs | Grayscale fade de l'image entière | On affiche `pcv.rgb2gray(img)` blurré au lieu de la distance couleur |
| IV.3 Mask | Feuille blanche avec trous noirs (taches de maladie) | Blob blanc plein sans trous | `_keep_largest` remplit le contour plein → destruction de l'info maladie |
| IV.4 Roi objects | Correct | Correct | — |
| IV.5 Analyze object | Correct | Correct | — |
| IV.6 Pseudolandmarks | Correct | Correct | — |
| IV.7 Color histogram | Correct | Correct | — |

## Fichiers impactés

- **Modifier :** `Transformation.py` — fonctions `_build_mask` et `_keep_largest`
- **Supprimer :** `_keep_largest` (obsolète après le fix)

---

## Task 1 : Supprimer `_keep_largest` et corriger `_build_mask`

**Fichier :** `Transformation.py`

Le masque doit conserver les trous internes (taches de maladie). La solution :
- Ne plus appeler `_keep_largest` (qui remplissait le contour en plein)
- Ne plus dilater (`pcv.dilate`) qui débordait sur les bords et effaçait les trous fins
- Retourner `blur_d` (la blur de la distance couleur) au lieu du grayscale pour l'affichage

**Files:**
- Modify: `Transformation.py` — fonctions `_keep_largest` et `_build_mask`

- [ ] **Step 1 : Supprimer `_keep_largest` et mettre à jour `_build_mask`**

Remplacer dans `Transformation.py` :

```python
# AVANT
def _keep_largest(mask):
    cnts, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not cnts:
        return mask
    out = np.zeros_like(mask)
    cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    return out


def _build_mask(img):
    h, w = img.shape[:2]
    m = 20
    corners = np.vstack([
        img[:m, :m].reshape(-1, 3),
        img[:m, w - m:].reshape(-1, 3),
        img[h - m:, :m].reshape(-1, 3),
        img[h - m:, w - m:].reshape(-1, 3),
    ])
    bg = np.median(corners, axis=0).astype(np.float32)
    diff = np.linalg.norm(img.astype(np.float32) - bg, axis=2)
    diff_u8 = np.clip(diff * 2, 0, 255).astype(np.uint8)
    blur_d = pcv.gaussian_blur(diff_u8, ksize=(5, 5))
    mask = pcv.threshold.otsu(blur_d, object_type='light')
    mask = pcv.fill(mask, size=200)
    mask = pcv.dilate(mask, ksize=5, i=1)
    mask = _keep_largest(mask)
    gray = pcv.rgb2gray(img)
    blur = pcv.gaussian_blur(gray, ksize=(5, 5))
    return mask, blur
```

Par :

```python
# APRÈS — pas de _keep_largest, pas de dilate, blur_d utilisé pour affichage
def _build_mask(img):
    h, w = img.shape[:2]
    m = 20
    corners = np.vstack([
        img[:m, :m].reshape(-1, 3),
        img[:m, w - m:].reshape(-1, 3),
        img[h - m:, :m].reshape(-1, 3),
        img[h - m:, w - m:].reshape(-1, 3),
    ])
    bg = np.median(corners, axis=0).astype(np.float32)
    diff = np.linalg.norm(img.astype(np.float32) - bg, axis=2)
    dmax = float(diff.max()) or 1.0
    diff_u8 = (diff / dmax * 255).astype(np.uint8)
    blur = pcv.gaussian_blur(diff_u8, ksize=(5, 5))
    mask = pcv.threshold.otsu(blur, object_type='light')
    mask = pcv.fill(mask, size=500)
    return mask, blur
```

- [ ] **Step 2 : Vérifier flake8**

```bash
flake8 Transformation.py
```

Attendu : aucune sortie (pas d'erreur).

- [ ] **Step 3 : Tester sur Apple_scab (fond gris)**

```bash
python3 Transformation.py -src augmented_directory/Apple_scab \
    -dst /tmp/fix_scab -mask 2>/dev/null | head -5
```

Vérifier visuellement `image (1)_Mask.JPG` :
- Fond noir ✓
- Feuille blanche avec trous noirs pour les taches ✓ (pas de blob plein)

- [ ] **Step 4 : Tester sur Apple_healthy (fond violet)**

```bash
python3 Transformation.py -src augmented_directory/Apple_healthy \
    -dst /tmp/fix_healthy -mask 2>/dev/null | head -5
```

Vérifier `image (1)_Mask.JPG` : toujours correct (feuille blanche, fond noir).

- [ ] **Step 5 : Tester sur Apple_Black_rot (fond gris béton)**

```bash
python3 Transformation.py -src augmented_directory/Apple_Black_rot \
    -dst /tmp/fix_rot -mask 2>/dev/null | head -5
```

Vérifier `image (1)_Mask.JPG` : feuille blanche avec taches noires visibles.

- [ ] **Step 6 : Vérifier Gaussian blur**

Vérifier `image (1)_Gaussian_blur.JPG` sur chaque classe :
- Fond : noir (distance = 0) ✓
- Corps de la feuille : blanc/très clair (distance maximale du fond) ✓
- Taches de maladie : gris (distance intermédiaire) — matches Figure IV.2

---

## Task 2 : Validation visuelle finale sur toutes les classes

**Files:**
- Read: `augmented_directory/*/image (1).JPG` (une par classe)
- Read: résultats dans `/tmp/fix_*/`

- [ ] **Step 1 : Lancer sur l'ensemble des 8 classes**

```bash
for cls in Apple_Black_rot Apple_healthy Apple_rust Apple_scab \
           Grape_Black_rot Grape_Esca Grape_healthy Grape_spot; do
    python3 Transformation.py \
        -src augmented_directory/$cls \
        -dst /tmp/fix_all/$cls -mask 2>/dev/null
    echo "Done: $cls"
done
```

- [ ] **Step 2 : Vérifier flake8 une dernière fois**

```bash
flake8 Transformation.py
```

Attendu : aucune sortie.

- [ ] **Step 3 : Comparer visuellement les 6 panneaux à la Figure IV du sujet**

Checker pour chaque classe :
- `_Gaussian_blur.JPG` → fond noir, feuille claire ✓
- `_Mask.JPG` → feuille blanche avec trous pour les lésions ✓
- `_Roi_objects.JPG` → feuille verte + rectangle bleu ✓
- `_Analyze_object.JPG` → contour magenta + hull bleu + axes ✓
- `_Pseudolandmarks.JPG` → points bleus/jaunes/oranges ✓
- `_Color_histogram.jpg` → 9 canaux colorés ✓

---

## Couverture du spec

| Requirement | Couvert par |
|---|---|
| ≥6 transformations | Task 1 (6 panneaux) |
| Gaussian blur | Task 1 Step 1 (blur = distance blur) |
| Mask | Task 1 Step 1 (mask sans fill plein) |
| ROI objects | inchangé, déjà correct |
| Analyze object | inchangé, déjà correct |
| Pseudolandmarks | inchangé, déjà correct |
| Color histogram | inchangé, déjà correct |
| Mode image unique → display | inchangé |
| Mode `-src/-dst/-mask` → save | inchangé |
| flake8 | Step 2 de chaque task |
| Robustesse multi-fond | Task 2 (8 classes) |
