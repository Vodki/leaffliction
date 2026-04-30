# Design — Distribution.py

## Objectif

Analyser la distribution d'un dataset de classification de maladies foliaires.
Prend un répertoire en argument, regroupe les classes par type de plante, et affiche
un pie chart + un bar chart pour chaque plante dans une unique figure matplotlib.

## Usage

```bash
./Distribution.py <directory>
```

Exemple : `./Distribution.py images/`

## Architecture

Un seul fichier `Distribution.py`. Structure :

```
count_images(directory) → dict[str, int]
group_by_plant(counts)  → dict[str, dict[str, int]]
plot_distribution(data) → None  (affiche plt.show())
main()
```

## Détail des fonctions

### `count_images(directory)`

- Parcourt `os.listdir(directory)`
- Pour chaque entrée qui est un dossier : compte le nombre de fichiers qu'il contient
- Retourne `{"Apple_Black_rot": 620, "Apple_healthy": 1647, ...}`
- Lève `SystemExit` si le répertoire n'existe pas

### `group_by_plant(counts)`

- Pour chaque clé, split sur le premier `_` : `"Apple_Black_rot".split("_", 1)` → `["Apple", "Black_rot"]`
- Regroupe dans un dict imbriqué : `{"Apple": {"Black_rot": 620, ...}, "Grape": {...}}`
- Détection automatique des plantes (pas de liste codée en dur)

### `plot_distribution(data)`

- Figure matplotlib : `plt.subplots(nrows=N, ncols=2)` où N = nombre de plantes
- Pour chaque plante (ligne) :
  - **Colonne gauche** : pie chart avec labels (noms de maladie) et pourcentages (`autopct="%1.1f%%"`)
  - **Colonne droite** : bar chart, axe Y = nombre d'images, axe X = noms de maladie
- Titre global : `"Leaffliction — Dataset Distribution"`
- Chaque sous-titre indique la plante : `"Apple"`, `"Grape"`, etc.
- `plt.tight_layout()` avant `plt.show()`

## Layout visuel

```
┌─────────────────────────┬─────────────────────────┐
│   Pie — Apple           │   Bar — Apple           │
│   (4 tranches)          │   (4 barres)            │
├─────────────────────────┼─────────────────────────┤
│   Pie — Grape           │   Bar — Grape           │
│   (4 tranches)          │   (4 barres)            │
└─────────────────────────┴─────────────────────────┘
```

## Contraintes

- Passe `flake8` sans erreur
- Dépendances : `matplotlib` uniquement (+ stdlib `os`, `sys`)
- Les labels du bar chart sont les noms de maladie courts (ex : `"Black_rot"`, `"healthy"`)
- Compatible avec n'importe quelle structure `{Plante}_{Maladie}/` (pas hardcodé pour Apple/Grape uniquement)
