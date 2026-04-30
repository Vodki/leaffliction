# Augmentation.py Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Écrire `Augmentation.py` qui prend une image (affichage + sauvegarde de 6 variantes) ou un répertoire (équilibrage automatique du dataset par augmentation).

**Architecture:** Un seul fichier `Augmentation.py` avec des fonctions pures pour chaque transformation (`apply_*`), des fonctions d'orchestration (`augment_image`, `save_augmentations`, `display_augmentations`) et un mode batch (`balance_directory`). La détection du mode se fait via `os.path.isfile` vs `os.path.isdir`.

**Tech Stack:** Python 3, `opencv-python` (cv2), `numpy`, `matplotlib`, stdlib (`os`, `sys`, `random`, `itertools`)

---

## Structure des fichiers

| Fichier | Action | Rôle |
|---|---|---|
| `Augmentation.py` | Créer | Programme principal |
| `tests/test_augmentation.py` | Créer | Tests unitaires |

---

## Task 1 : Les 6 fonctions de transformation

**Files:**
- Create: `Augmentation.py`
- Create: `tests/test_augmentation.py`

- [ ] **Step 1 : Écrire les tests des 6 transforms**

Créer `tests/test_augmentation.py` :

```python
import matplotlib
matplotlib.use("Agg")
import os  # noqa: E402
import tempfile  # noqa: E402
import numpy as np  # noqa: E402
import cv2  # noqa: E402


def make_img():
    """Image 100x100 BGR avec contenu distinctif."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:80, 20:80] = [128, 64, 32]
    img[40:60, 40:60] = [255, 200, 100]
    return img


def test_apply_flip_shape():
    from Augmentation import apply_flip
    img = make_img()
    result = apply_flip(img)
    assert result.shape == img.shape


def test_apply_flip_differs():
    from Augmentation import apply_flip
    img = make_img()
    assert not np.array_equal(apply_flip(img), img)


def test_apply_rotate_shape():
    from Augmentation import apply_rotate
    img = make_img()
    assert apply_rotate(img).shape == img.shape


def test_apply_rotate_differs():
    from Augmentation import apply_rotate
    img = make_img()
    assert not np.array_equal(apply_rotate(img), img)


def test_apply_crop_shape():
    from Augmentation import apply_crop
    img = make_img()
    assert apply_crop(img).shape == img.shape


def test_apply_crop_differs():
    from Augmentation import apply_crop
    img = make_img()
    assert not np.array_equal(apply_crop(img), img)


def test_apply_distortion_shape():
    from Augmentation import apply_distortion
    img = make_img()
    assert apply_distortion(img).shape == img.shape


def test_apply_distortion_differs():
    from Augmentation import apply_distortion
    img = make_img()
    assert not np.array_equal(apply_distortion(img), img)


def test_apply_blur_shape():
    from Augmentation import apply_blur
    img = make_img()
    assert apply_blur(img).shape == img.shape


def test_apply_blur_differs():
    from Augmentation import apply_blur
    img = make_img()
    assert not np.array_equal(apply_blur(img), img)


def test_apply_contrast_shape():
    from Augmentation import apply_contrast
    img = make_img()
    assert apply_contrast(img).shape == img.shape


def test_apply_contrast_differs():
    from Augmentation import apply_contrast
    img = make_img()
    assert not np.array_equal(apply_contrast(img), img)
```

- [ ] **Step 2 : Lancer les tests — vérifier qu'ils échouent**

```bash
pytest tests/test_augmentation.py -k "apply" -v
```

Résultat attendu : `ImportError` ou `ModuleNotFoundError` (Augmentation.py n'existe pas encore).

- [ ] **Step 3 : Créer Augmentation.py avec les 6 fonctions**

```python
#!/usr/bin/env python3
import os
import sys
import itertools
import numpy as np
import cv2
import matplotlib.pyplot as plt


AUGMENT_NAMES = ["Flip", "Rotate", "Crop", "Distortion", "Blur", "Contrast"]


def apply_flip(img):
    return cv2.flip(img, 1)


def apply_rotate(img):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 45, 1.0)
    return cv2.warpAffine(img, M, (w, h))


def apply_crop(img):
    h, w = img.shape[:2]
    mh, mw = int(h * 0.1), int(w * 0.1)
    cropped = img[mh:h - mh, mw:w - mw]
    return cv2.resize(cropped, (w, h))


def apply_distortion(img):
    h, w = img.shape[:2]
    k = 0.3
    cx, cy = w / 2.0, h / 2.0
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    map_x, map_y = np.meshgrid(xs, ys)
    nx = (map_x - cx) / cx
    ny = (map_y - cy) / cy
    r2 = nx ** 2 + ny ** 2
    factor = 1 + k * r2
    map_x = (cx + nx * factor * cx).astype(np.float32)
    map_y = (cy + ny * factor * cy).astype(np.float32)
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR)


def apply_blur(img):
    return cv2.GaussianBlur(img, (15, 15), 0)


def apply_contrast(img):
    return cv2.convertScaleAbs(img, alpha=1.5, beta=30)
```

- [ ] **Step 4 : Lancer les tests — vérifier qu'ils passent**

```bash
pytest tests/test_augmentation.py -k "apply" -v
```

Résultat attendu : 12 tests PASS.

- [ ] **Step 5 : Vérifier flake8**

```bash
flake8 Augmentation.py
```

Résultat attendu : aucune erreur.

---

## Task 2 : augment_image

**Files:**
- Modify: `Augmentation.py`
- Modify: `tests/test_augmentation.py`

- [ ] **Step 1 : Écrire le test**

Ajouter dans `tests/test_augmentation.py` :

```python
def test_augment_image_keys():
    from Augmentation import augment_image
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "leaf.JPG")
        cv2.imwrite(path, make_img())
        result = augment_image(path)
        assert set(result.keys()) == {
            "Flip", "Rotate", "Crop", "Distortion", "Blur", "Contrast"
        }


def test_augment_image_shapes():
    from Augmentation import augment_image
    with tempfile.TemporaryDirectory() as tmpdir:
        img = make_img()
        path = os.path.join(tmpdir, "leaf.JPG")
        cv2.imwrite(path, img)
        result = augment_image(path)
        for arr in result.values():
            assert isinstance(arr, np.ndarray)
            assert arr.shape == img.shape
```

- [ ] **Step 2 : Lancer les tests — vérifier qu'ils échouent**

```bash
pytest tests/test_augmentation.py -k "augment_image" -v
```

Résultat attendu : `ImportError` (fonction pas encore définie).

- [ ] **Step 3 : Implémenter augment_image**

Ajouter dans `Augmentation.py` (après les `apply_*`) :

```python
AUGMENT_FUNCS = [
    ("Flip", apply_flip),
    ("Rotate", apply_rotate),
    ("Crop", apply_crop),
    ("Distortion", apply_distortion),
    ("Blur", apply_blur),
    ("Contrast", apply_contrast),
]


def augment_image(path):
    img = cv2.imread(path)
    if img is None:
        print(f"Error: cannot read '{path}'", file=sys.stderr)
        sys.exit(1)
    return {name: func(img) for name, func in AUGMENT_FUNCS}
```

- [ ] **Step 4 : Lancer les tests — vérifier qu'ils passent**

```bash
pytest tests/test_augmentation.py -k "augment_image" -v
```

Résultat attendu : 2 tests PASS.

---

## Task 3 : save_augmentations

**Files:**
- Modify: `Augmentation.py`
- Modify: `tests/test_augmentation.py`

- [ ] **Step 1 : Écrire le test**

Ajouter dans `tests/test_augmentation.py` :

```python
def test_save_augmentations_creates_files():
    from Augmentation import augment_image, save_augmentations
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "image (1).JPG")
        cv2.imwrite(path, make_img())
        augmented = augment_image(path)
        save_augmentations(path, augmented)
        for suffix in ["Flip", "Rotate", "Crop", "Distortion", "Blur", "Contrast"]:
            expected = os.path.join(tmpdir, f"image (1)_{suffix}.JPG")
            assert os.path.isfile(expected), f"Fichier manquant : {expected}"


def test_save_augmentations_preserves_extension():
    from Augmentation import augment_image, save_augmentations
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "leaf.png")
        cv2.imwrite(path, make_img())
        augmented = augment_image(path)
        save_augmentations(path, augmented)
        assert os.path.isfile(os.path.join(tmpdir, "leaf_Flip.png"))
```

- [ ] **Step 2 : Lancer les tests — vérifier qu'ils échouent**

```bash
pytest tests/test_augmentation.py -k "save_augmentations" -v
```

Résultat attendu : `ImportError`.

- [ ] **Step 3 : Implémenter save_augmentations**

Ajouter dans `Augmentation.py` :

```python
def save_augmentations(path, augmented):
    base, ext = os.path.splitext(path)
    for name, img in augmented.items():
        out_path = f"{base}_{name}{ext}"
        cv2.imwrite(out_path, img)
```

- [ ] **Step 4 : Lancer les tests — vérifier qu'ils passent**

```bash
pytest tests/test_augmentation.py -k "save_augmentations" -v
```

Résultat attendu : 2 tests PASS.

---

## Task 4 : display_augmentations

**Files:**
- Modify: `Augmentation.py`
- Modify: `tests/test_augmentation.py`

- [ ] **Step 1 : Écrire le test**

Ajouter dans `tests/test_augmentation.py` :

```python
def test_display_augmentations_does_not_crash():
    import matplotlib.pyplot as plt
    from Augmentation import augment_image, display_augmentations
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "leaf.JPG")
        cv2.imwrite(path, make_img())
        original = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        augmented = augment_image(path)
        display_augmentations(original, augmented)
        fig = plt.gcf()
        assert len(fig.axes) == 8  # grille 2x4
        plt.close("all")
```

- [ ] **Step 2 : Lancer le test — vérifier qu'il échoue**

```bash
pytest tests/test_augmentation.py -k "display" -v
```

Résultat attendu : `ImportError`.

- [ ] **Step 3 : Implémenter display_augmentations**

Ajouter dans `Augmentation.py` :

```python
def display_augmentations(original, augmented):
    images = [("Original", original)] + [
        (name, cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        for name, img in augmented.items()
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Data Augmentation", fontsize=14)
    for i, ax in enumerate(axes.flat):
        if i < len(images):
            title, img = images[i]
            ax.imshow(img)
            ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.show()
```

- [ ] **Step 4 : Lancer le test — vérifier qu'il passe**

```bash
pytest tests/test_augmentation.py -k "display" -v
```

Résultat attendu : 1 test PASS.

---

## Task 5 : balance_directory (mode batch)

**Files:**
- Modify: `Augmentation.py`
- Modify: `tests/test_augmentation.py`

- [ ] **Step 1 : Écrire les tests**

Ajouter dans `tests/test_augmentation.py` :

```python
def _make_class(path, n):
    """Crée n vraies images JPG dans path."""
    os.makedirs(path, exist_ok=True)
    for i in range(n):
        cv2.imwrite(os.path.join(path, f"img{i}.JPG"), make_img())


def _count_originals(path):
    suffixes = {"_Flip", "_Rotate", "_Crop", "_Distortion", "_Blur", "_Contrast"}
    return len([
        f for f in os.listdir(path)
        if os.path.isfile(os.path.join(path, f))
        and not any(s in f for s in suffixes)
    ])


def _count_all(path):
    return len([
        f for f in os.listdir(path)
        if os.path.isfile(os.path.join(path, f))
    ])


def test_balance_directory_equalizes_classes():
    from Augmentation import balance_directory
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_class(os.path.join(tmpdir, "Plant_healthy"), 4)
        _make_class(os.path.join(tmpdir, "Plant_disease"), 2)
        balance_directory(tmpdir)
        assert _count_all(os.path.join(tmpdir, "Plant_healthy")) == 4
        assert _count_all(os.path.join(tmpdir, "Plant_disease")) == 4


def test_balance_directory_idempotent():
    """Relancer balance_directory ne génère pas de fichiers en double."""
    from Augmentation import balance_directory
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_class(os.path.join(tmpdir, "Plant_healthy"), 3)
        _make_class(os.path.join(tmpdir, "Plant_sick"), 1)
        balance_directory(tmpdir)
        total_after_first = _count_all(os.path.join(tmpdir, "Plant_sick"))
        balance_directory(tmpdir)
        assert _count_all(os.path.join(tmpdir, "Plant_sick")) == total_after_first


def test_balance_directory_already_balanced():
    from Augmentation import balance_directory
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_class(os.path.join(tmpdir, "Plant_a"), 3)
        _make_class(os.path.join(tmpdir, "Plant_b"), 3)
        balance_directory(tmpdir)
        assert _count_all(os.path.join(tmpdir, "Plant_a")) == 3
        assert _count_all(os.path.join(tmpdir, "Plant_b")) == 3
```

- [ ] **Step 2 : Lancer les tests — vérifier qu'ils échouent**

```bash
pytest tests/test_augmentation.py -k "balance" -v
```

Résultat attendu : `ImportError`.

- [ ] **Step 3 : Implémenter balance_directory**

Ajouter dans `Augmentation.py` :

```python
def _is_original(filename):
    return not any(f"_{s}" in filename for s in AUGMENT_NAMES)


def _count_originals_in(class_path):
    return [
        os.path.join(class_path, f)
        for f in os.listdir(class_path)
        if os.path.isfile(os.path.join(class_path, f)) and _is_original(f)
    ]


def balance_directory(directory):
    classes = {
        name: os.path.join(directory, name)
        for name in os.listdir(directory)
        if os.path.isdir(os.path.join(directory, name))
    }
    originals = {name: _count_originals_in(path)
                 for name, path in classes.items()}
    counts = {name: len(paths) for name, paths in originals.items()}
    if not counts:
        return
    target = max(counts.values())
    for name, class_path in classes.items():
        needed = target - counts[name]
        if needed <= 0:
            print(f"{name}: {counts[name]} → OK")
            continue
        combos = list(itertools.product(originals[name], AUGMENT_FUNCS))
        generated = 0
        for img_path, (suffix, func) in itertools.islice(
            itertools.cycle(combos), needed
        ):
            base, ext = os.path.splitext(img_path)
            out_path = f"{base}_{suffix}{ext}"
            if os.path.isfile(out_path):
                continue
            img = cv2.imread(img_path)
            if img is not None:
                cv2.imwrite(out_path, func(img))
                generated += 1
        print(f"{name}: {counts[name]} → {counts[name] + generated} "
              f"(ajout de {generated} images)")
```

- [ ] **Step 4 : Lancer les tests — vérifier qu'ils passent**

```bash
pytest tests/test_augmentation.py -k "balance" -v
```

Résultat attendu : 3 tests PASS.

---

## Task 6 : main() et dispatch CLI

**Files:**
- Modify: `Augmentation.py`
- Modify: `tests/test_augmentation.py`

- [ ] **Step 1 : Écrire les tests**

Ajouter dans `tests/test_augmentation.py` :

```python
def test_main_single_image_saves_files(monkeypatch):
    import matplotlib.pyplot as plt
    from Augmentation import main
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "image (1).JPG")
        cv2.imwrite(path, make_img())
        monkeypatch.setattr(sys, "argv", ["Augmentation.py", path])
        monkeypatch.setattr(plt, "show", lambda: None)
        main()
        for suffix in ["Flip", "Rotate", "Crop", "Distortion", "Blur", "Contrast"]:
            assert os.path.isfile(
                os.path.join(tmpdir, f"image (1)_{suffix}.JPG")
            )


def test_main_batch_mode(monkeypatch):
    from Augmentation import main
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_class(os.path.join(tmpdir, "Plant_a"), 3)
        _make_class(os.path.join(tmpdir, "Plant_b"), 1)
        monkeypatch.setattr(sys, "argv", ["Augmentation.py", tmpdir])
        main()
        assert _count_all(os.path.join(tmpdir, "Plant_b")) == 3


def test_main_bad_argument(monkeypatch):
    from Augmentation import main
    monkeypatch.setattr(sys, "argv", ["Augmentation.py", "/nonexistent/path"])
    with pytest.raises(SystemExit):
        main()


def test_main_no_argument(monkeypatch):
    from Augmentation import main
    monkeypatch.setattr(sys, "argv", ["Augmentation.py"])
    with pytest.raises(SystemExit):
        main()
```

Ajouter `import sys` et `import pytest` en haut du fichier de test si pas déjà présents.

- [ ] **Step 2 : Lancer les tests — vérifier qu'ils échouent**

```bash
pytest tests/test_augmentation.py -k "main" -v
```

Résultat attendu : `ImportError` sur `main`.

- [ ] **Step 3 : Implémenter main()**

Ajouter à la fin de `Augmentation.py` :

```python
def main():
    if len(sys.argv) != 2:
        print("Usage: ./Augmentation.py <image_path|directory>", file=sys.stderr)
        sys.exit(1)
    arg = sys.argv[1]
    if os.path.isfile(arg):
        augmented = augment_image(arg)
        save_augmentations(arg, augmented)
        original = cv2.cvtColor(cv2.imread(arg), cv2.COLOR_BGR2RGB)
        display_augmentations(original, augmented)
    elif os.path.isdir(arg):
        balance_directory(arg)
    else:
        print(f"Error: '{arg}' is not a file or directory.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4 : Lancer les tests — vérifier qu'ils passent**

```bash
pytest tests/test_augmentation.py -k "main" -v
```

Résultat attendu : 4 tests PASS.

- [ ] **Step 5 : Lancer la suite complète**

```bash
pytest tests/test_augmentation.py -v
```

Résultat attendu : tous les tests PASS.

- [ ] **Step 6 : Vérifier flake8**

```bash
flake8 Augmentation.py
```

Résultat attendu : aucune erreur.

---

## Task 7 : Test manuel de bout en bout

- [ ] **Step 1 : Tester le mode image unique**

```bash
./Augmentation.py "images/Apple_rust/image (1).JPG"
```

Résultat attendu :
- Fenêtre matplotlib affichant 7 images (Original + 6 variantes) dans une grille 2×4
- 6 fichiers créés dans `images/Apple_rust/` :
  ```
  image (1)_Flip.JPG
  image (1)_Rotate.JPG
  image (1)_Crop.JPG
  image (1)_Distortion.JPG
  image (1)_Blur.JPG
  image (1)_Contrast.JPG
  ```

- [ ] **Step 2 : Tester le mode batch**

```bash
./Augmentation.py images/
```

Résultat attendu : log console indiquant le nombre d'images ajoutées par classe, toutes les classes atteignent le même total.

- [ ] **Step 3 : Vérifier le résultat de l'équilibrage**

```bash
./Distribution.py images/
```

Résultat attendu : toutes les classes ont un compte similaire (≈ 1647 images, la classe la plus grande).
