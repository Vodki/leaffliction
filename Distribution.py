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


def group_by_plant(counts):
    data = {}
    for class_name, count in counts.items():
        if "_" not in class_name:
            continue
        plant, disease = class_name.split("_", 1)
        if plant not in data:
            data[plant] = {}
        data[plant][disease] = count
    return data


def plot_distribution(data):
    plants = sorted(data.keys())
    n = len(plants)
    fig, axes = plt.subplots(nrows=n, ncols=2, figsize=(12, 5 * n))
    if n == 1:
        axes = [axes]
    fig.suptitle("Leaffliction — Dataset Distribution",
                 fontsize=14)
    for i, plant in enumerate(plants):
        diseases = list(data[plant].keys())
        counts = list(data[plant].values())
        axes[i][0].pie(counts, labels=diseases, autopct="%1.1f%%")
        axes[i][0].set_title(f"{plant} — Distribution")
        axes[i][1].bar(diseases, counts)
        axes[i][1].set_title(f"{plant} — Image count")
        axes[i][1].set_ylabel("Number of images")
    plt.tight_layout()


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
