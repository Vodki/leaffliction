# Distribution.py Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Créer `Distribution.py` — programme CLI qui lit un répertoire de classes d'images, groupe les classes par plante, et affiche un pie chart + bar chart par plante dans une figure matplotlib 2×N.

**Architecture:** Trois fonctions pures (`count_images`, `group_by_plant`, `plot_distribution`) + `main`. Chaque fonction a une responsabilité unique et est testable indépendamment. Zéro dépendance hors `matplotlib` et stdlib.

**Tech Stack:** Python 3, matplotlib, stdlib (`os`, `sys`). Tests : pytest.

### Task 1 : count_images

**Files:**
- Create: `Distribution.py`
- Create: `tests/test_distribution.py`

- [ ] **Step 1 : Créer `tests/test_distribution.py` avec les tests de `count_images`**

```python
import matplotlib
matplotlib.use("Agg")  # set before any matplotlib.pyplot import
import os
import sys
import tempfile
import pytest


def test_count_images_basic():
    with tempfile.TemporaryDirectory() as tmpdir:
        class_a = os.path.join(tmpdir, "Apple_Black_rot")
        class_b = os.path.join(tmpdir, "Grape_Esca")
        os.makedirs(class_a)
        os.makedirs(class_b)
        for i in range(3):
            open(os.path.join(class_a, f"img{i}.jpg"), "w").close()
        for i in range(5):
            open(os.path.join(class_b, f"img{i}.jpg"), "w").close()

        from Distribution import count_images
        result = count_images(tmpdir)
        assert result == {"Apple_Black_rot": 3, "Grape_Esca": 5}


def test_count_images_missing_dir():
    from Distribution import count_images
    with pytest.raises(SystemExit):
        count_images("/nonexistent/path/xyz_abc")
```

- [ ] **Step 2 : Vérifier que les tests échouent**

```bash
cd /home/louis/Desktop/test_leaffliction && python -m pytest tests/test_distribution.py::test_count_images_basic -v
```
Attendu : FAIL avec `ModuleNotFoundError`

- [ ] **Step 3 : Créer `Distribution.py` avec `count_images`**

```python
#!/usr/bin/env python3
import os
import sys
import matplotlib.pyplot as plt


def count_images(directory):
    if not os.path.isdir(directory):
        print(f"Error: '{directory}' is not a directory.", file=sys.stderr)
        sys.exit(1)
    counts = {}
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if os.path.isdir(path):
            counts[name] = len([
                f for f in os.listdir(path)
                if os.path.isfile(os.path.join(path, f))
            ])
    return counts
```

- [ ] **Step 4 : Vérifier que les tests passent**

```bash
cd /home/louis/Desktop/test_leaffliction && python -m pytest tests/test_distribution.py::test_count_images_basic tests/test_distribution.py::test_count_images_missing_dir -v
```
Attendu : 2 PASSED

---

### Task 2 : group_by_plant

**Files:**
- Modify: `Distribution.py` (ajouter fonction après `count_images`)
- Modify: `tests/test_distribution.py` (ajouter tests en bas)

- [ ] **Step 1 : Ajouter les tests de `group_by_plant` dans `tests/test_distribution.py`**

```python
def test_group_by_plant():
    from Distribution import group_by_plant
    counts = {
        "Apple_Black_rot": 620,
        "Apple_healthy": 1647,
        "Apple_rust": 275,
        "Grape_Esca": 1382,
        "Grape_healthy": 422,
    }
    result = group_by_plant(counts)
    assert result == {
        "Apple": {"Black_rot": 620, "healthy": 1647, "rust": 275},
        "Grape": {"Esca": 1382, "healthy": 422},
    }


def test_group_by_plant_compound_disease():
    from Distribution import group_by_plant
    counts = {"Grape_Black_rot": 1178, "Grape_spot": 1075}
    result = group_by_plant(counts)
    assert result == {
        "Grape": {"Black_rot": 1178, "spot": 1075},
    }
```

- [ ] **Step 2 : Vérifier que les tests échouent**

```bash
cd /home/louis/Desktop/test_leaffliction && python -m pytest tests/test_distribution.py::test_group_by_plant -v
```
Attendu : FAIL avec `ImportError`

- [ ] **Step 3 : Ajouter `group_by_plant` dans `Distribution.py` après `count_images`**

```python
def group_by_plant(counts):
    data = {}
    for class_name, count in counts.items():
        plant, disease = class_name.split("_", 1)
        if plant not in data:
            data[plant] = {}
        data[plant][disease] = count
    return data
```

- [ ] **Step 4 : Vérifier que tous les tests passent**

```bash
cd /home/louis/Desktop/test_leaffliction && python -m pytest tests/test_distribution.py -v
```
Attendu : 4 PASSED

---

### Task 3 : plot_distribution

**Files:**
- Modify: `Distribution.py` (ajouter fonction après `group_by_plant`)
- Modify: `tests/test_distribution.py` (ajouter test en bas)

- [ ] **Step 1 : Ajouter le test de `plot_distribution` dans `tests/test_distribution.py`**

```python
def test_plot_distribution_axes_count():
    import matplotlib.pyplot as plt
    from Distribution import plot_distribution
    data = {
        "Apple": {"Black_rot": 620, "healthy": 1647},
        "Grape": {"Esca": 1382, "healthy": 422},
    }
    plot_distribution(data)
    fig = plt.gcf()
    assert len(fig.axes) == 4  # 2 plantes × 2 graphiques
    plt.close("all")
```

- [ ] **Step 2 : Vérifier que le test échoue**

```bash
cd /home/louis/Desktop/test_leaffliction && python -m pytest tests/test_distribution.py::test_plot_distribution_axes_count -v
```
Attendu : FAIL avec `ImportError`

- [ ] **Step 3 : Ajouter `plot_distribution` dans `Distribution.py` après `group_by_plant`**

```python
def plot_distribution(data):
    plants = sorted(data.keys())
    n = len(plants)
    fig, axes = plt.subplots(nrows=n, ncols=2, figsize=(12, 5 * n))
    if n == 1:
        axes = [axes]
    fig.suptitle("Leaffliction — Dataset Distribution", fontsize=14)
    for i, plant in enumerate(plants):
        diseases = list(data[plant].keys())
        counts = list(data[plant].values())
        axes[i][0].pie(counts, labels=diseases, autopct="%1.1f%%")
        axes[i][0].set_title(f"{plant} — Distribution")
        axes[i][1].bar(diseases, counts)
        axes[i][1].set_title(f"{plant} — Image count")
        axes[i][1].set_ylabel("Number of images")
    plt.tight_layout()
```

- [ ] **Step 4 : Vérifier que tous les tests passent**

```bash
cd /home/louis/Desktop/test_leaffliction && python -m pytest tests/test_distribution.py -v
```
Attendu : 5 PASSED

---

### Task 4 : main, CLI et flake8

**Files:**
- Modify: `Distribution.py` (ajouter `main` et bloc `__main__` à la fin)

- [ ] **Step 1 : Ajouter `main()` et le bloc `__main__` à la fin de `Distribution.py`**

```python
def main():
    if len(sys.argv) != 2:
        print("Usage: ./Distribution.py <directory>", file=sys.stderr)
        sys.exit(1)
    directory = sys.argv[1]
    counts = count_images(directory)
    data = group_by_plant(counts)
    plot_distribution(data)
    plt.show()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2 : Rendre le script exécutable**

```bash
chmod +x /home/louis/Desktop/test_leaffliction/Distribution.py
```

- [ ] **Step 3 : Vérifier flake8**

```bash
cd /home/louis/Desktop/test_leaffliction && flake8 Distribution.py
```
Attendu : aucune sortie (zéro erreur)

- [ ] **Step 4 : Lancer tous les tests**

```bash
cd /home/louis/Desktop/test_leaffliction && python -m pytest tests/ -v
```
Attendu : 5 PASSED

- [ ] **Step 5 : Test d'intégration manuel**

```bash
cd /home/louis/Desktop/test_leaffliction && ./Distribution.py images/
```
Attendu : une figure matplotlib s'ouvre avec 4 graphiques (pie Apple, bar Apple, pie Grape, bar Grape) et les données réelles du dataset.
