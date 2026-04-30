#!/usr/bin/env python3
import os
import sys
import shutil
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
    map_x = (cx + nx / factor * cx).astype(np.float32)
    map_y = (cy + ny / factor * cy).astype(np.float32)
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR)


def apply_blur(img):
    return cv2.GaussianBlur(img, (15, 15), 0)


def apply_contrast(img):
    return cv2.convertScaleAbs(img, alpha=1.5, beta=30)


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


def save_augmentations(path, augmented):
    base, ext = os.path.splitext(path)
    for name, img in augmented.items():
        out_path = f"{base}_{name}{ext}"
        cv2.imwrite(out_path, img)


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


def copy_and_balance(src, dst):
    for class_name in os.listdir(src):
        src_class = os.path.join(src, class_name)
        if not os.path.isdir(src_class):
            continue
        dst_class = os.path.join(dst, class_name)
        os.makedirs(dst_class, exist_ok=True)
        for fname in os.listdir(src_class):
            if _is_original(fname):
                shutil.copy2(
                    os.path.join(src_class, fname),
                    os.path.join(dst_class, fname)
                )
    balance_directory(dst)


def main():
    if len(sys.argv) == 3:
        src, dst = sys.argv[1], sys.argv[2]
        if not os.path.isdir(src):
            print(f"Error: '{src}' is not a directory.", file=sys.stderr)
            sys.exit(1)
        os.makedirs(dst, exist_ok=True)
        copy_and_balance(src, dst)
    elif len(sys.argv) == 2:
        arg = sys.argv[1]
        if os.path.isfile(arg):
            augmented = augment_image(arg)
            save_augmentations(arg, augmented)
            original = cv2.cvtColor(cv2.imread(arg), cv2.COLOR_BGR2RGB)
            display_augmentations(original, augmented)
        elif os.path.isdir(arg):
            balance_directory(arg)
        else:
            print(
                f"Error: '{arg}' is not a file or directory.",
                file=sys.stderr
            )
            sys.exit(1)
    else:
        print(
            "Usage: ./Augmentation.py <image_path|directory> "
            "[destination_directory]",
            file=sys.stderr
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
