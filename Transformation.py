#!/usr/bin/env python3
import sys
import os
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from plantcv import plantcv as pcv

pcv.params.debug = None


def _clean_mask(raw):
    # Build convex hull of all significant fragments to bridge internal gaps,
    # then AND with raw so disease-spot holes (dark within leaf) are kept.
    cnts, _ = cv2.findContours(
        raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not cnts:
        return raw
    max_area = cv2.contourArea(max(cnts, key=cv2.contourArea))
    big = [c for c in cnts if cv2.contourArea(c) > max_area * 0.05]
    hull = cv2.convexHull(np.vstack(big))
    solid = np.zeros_like(raw)
    cv2.drawContours(solid, [hull], -1, 255, -1)
    return cv2.bitwise_and(raw, solid)


def _build_mask(img):
    # Gaussian blur display: saturation channel — green leaf bright, neutral
    # background dark, disease spots darker (standard plantCV approach).
    blur = pcv.gaussian_blur(pcv.rgb2gray_hsv(img, 's'), ksize=(5, 5))
    # Mask computation: Lab chroma (a*, b*) distance — lightness-independent,
    # robust to colored backgrounds (purple, gray, concrete).
    h, w = img.shape[:2]
    m = 20
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    corners = np.vstack([
        lab[:m, :m].reshape(-1, 3),
        lab[:m, w - m:].reshape(-1, 3),
        lab[h - m:, :m].reshape(-1, 3),
        lab[h - m:, w - m:].reshape(-1, 3),
    ])
    bg = np.median(corners, axis=0)
    diff = np.linalg.norm(lab[:, :, 1:] - bg[1:], axis=2)
    dmax = float(diff.max()) or 1.0
    diff_u8 = (diff / dmax * 255).astype(np.uint8)
    comp = pcv.gaussian_blur(diff_u8, ksize=(5, 5))
    comp = cv2.normalize(comp, None, 0, 255, cv2.NORM_MINMAX)
    mask = pcv.threshold.otsu(comp, object_type='light')
    mask = pcv.fill(mask, size=500)
    mask = _clean_mask(mask)
    return mask, blur


def _largest_cnt(mask):
    cnts, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not cnts:
        return None
    return max(cnts, key=cv2.contourArea)


def _roi_objects_img(img, mask):
    roi = pcv.roi.rectangle(
        img=img, x=0, y=0, h=img.shape[0], w=img.shape[1]
    )
    filtered = pcv.roi.filter(mask=mask, roi=roi, roi_type='partial')
    out = img.copy()
    cnts, _ = cv2.findContours(
        filtered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if cnts:
        cv2.drawContours(out, cnts, -1, (0, 255, 0), -1)
    h, w = img.shape[:2]
    cv2.rectangle(out, (0, 0), (w - 1, h - 1), (255, 0, 0), 3)
    return out, filtered


def _analyze_object_img(img, mask):
    c = _largest_cnt(mask)
    if c is None:
        return img.copy()
    out = img.copy()
    cv2.drawContours(out, [c], -1, (255, 0, 255), 2)
    cv2.drawContours(out, [cv2.convexHull(c)], -1, (255, 0, 0), 2)
    if len(c) >= 5:
        (cx, cy), (ma, mi), angle = cv2.fitEllipse(c)
        cx, cy = int(cx), int(cy)
        a, b = ma / 2, mi / 2
        rad = np.deg2rad(angle)
        cv2.line(
            out,
            (int(cx + a * np.sin(rad)), int(cy - a * np.cos(rad))),
            (int(cx - a * np.sin(rad)), int(cy + a * np.cos(rad))),
            (255, 0, 255), 2
        )
        cv2.line(
            out,
            (int(cx + b * np.cos(rad)), int(cy + b * np.sin(rad))),
            (int(cx - b * np.cos(rad)), int(cy - b * np.sin(rad))),
            (0, 0, 255), 2
        )
    return out


def _pseudolandmarks_img(img, mask):
    top, center, bottom = pcv.homology.x_axis_pseudolandmarks(
        img=img, mask=mask
    )
    out = img.copy()
    for pt in top:
        cv2.circle(out, (int(pt[0][0]), int(pt[0][1])), 4, (255, 0, 0), -1)
    for pt in center:
        cv2.circle(
            out, (int(pt[0][0]), int(pt[0][1])), 4, (0, 128, 255), -1
        )
    for pt in bottom:
        cv2.circle(
            out, (int(pt[0][0]), int(pt[0][1])), 4, (0, 255, 255), -1
        )
    return out


def _hist_fig(img, mask=None):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    channels = [
        ('blue', img[:, :, 0], 'blue'),
        ('blue-yellow', lab[:, :, 2], '#b5b200'),
        ('green', img[:, :, 1], 'green'),
        ('green-magenta', lab[:, :, 1], 'magenta'),
        ('hue', hsv[:, :, 0], 'purple'),
        ('lightness', lab[:, :, 0], 'black'),
        ('red', img[:, :, 2], 'red'),
        ('saturation', hsv[:, :, 1], 'cyan'),
        ('value', hsv[:, :, 2], 'orange'),
    ]
    total = img.shape[0] * img.shape[1]
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, ch, color in channels:
        hist = cv2.calcHist([ch], [0], mask, [256], [0, 256]).flatten()
        ax.plot(hist / total * 100, color=color, label=name, linewidth=1)
    ax.set_xlabel('Pixel intensity')
    ax.set_ylabel('Proportion of pixels (%)')
    ax.legend(loc='upper right', title='color Channel', fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def _to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def display_single(image_path):
    img, _, _ = pcv.readimage(image_path)
    if img is None:
        print(f"Error: cannot read '{image_path}'", file=sys.stderr)
        sys.exit(1)
    mask, blur = _build_mask(img)
    roi_img, filtered = _roi_objects_img(img, mask)
    panels = [
        ('Original', _to_rgb(img), {}),
        ('Gaussian blur', blur, {'cmap': 'gray'}),
        ('Mask', _to_rgb(pcv.apply_mask(img, mask, 'black')), {}),
        ('Roi objects', _to_rgb(roi_img), {}),
        ('Analyze object', _to_rgb(_analyze_object_img(img, filtered)), {}),
        (
            'Pseudolandmarks',
            _to_rgb(_pseudolandmarks_img(img, filtered)),
            {}
        ),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(os.path.basename(image_path))
    for ax, (title, data, kw) in zip(axes.flat, panels):
        ax.imshow(data, **kw)
        ax.set_title(title)
    fig.tight_layout()
    plt.show()
    fig_h = _hist_fig(img, filtered)
    fig_h.suptitle('Color histogram')
    plt.show()


def _save_single(image_path, dst_dir, with_mask):
    img, _, _ = pcv.readimage(image_path)
    if img is None:
        return
    mask, blur = _build_mask(img)
    roi_img, filtered = _roi_objects_img(img, mask)
    blur_bgr = cv2.cvtColor(blur, cv2.COLOR_GRAY2BGR)
    base = os.path.splitext(os.path.basename(image_path))[0]
    to_save = [
        ('Original', img),
        ('Gaussian_blur', blur_bgr),
        ('Roi_objects', roi_img),
        ('Analyze_object', _analyze_object_img(img, filtered)),
        ('Pseudolandmarks', _pseudolandmarks_img(img, filtered)),
    ]
    if with_mask:
        to_save.append(('Mask', pcv.apply_mask(img, mask, 'black')))
    for name, result in to_save:
        cv2.imwrite(os.path.join(dst_dir, f"{base}_{name}.JPG"), result)
    fig = _hist_fig(img, filtered)
    fig.savefig(os.path.join(dst_dir, f"{base}_Color_histogram.jpg"))
    plt.close(fig)


def _process_directory(src, dst, with_mask):
    exts = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
    for dirpath, _, filenames in os.walk(src):
        images = [f for f in filenames if os.path.splitext(f)[1] in exts]
        if not images:
            continue
        rel = os.path.relpath(dirpath, src)
        out_dir = dst if rel == '.' else os.path.join(dst, rel)
        os.makedirs(out_dir, exist_ok=True)
        for fname in sorted(images):
            _save_single(os.path.join(dirpath, fname), out_dir, with_mask)
            print(f"Processed: {os.path.join(rel, fname)}")


def main():
    parser = argparse.ArgumentParser(
        prog='Transformation.py',
        description='Apply image transformations to leaf images.'
    )
    parser.add_argument('image', nargs='?', help='Path to a single image')
    parser.add_argument('-src', metavar='DIR', help='Source directory')
    parser.add_argument('-dst', metavar='DIR', help='Destination directory')
    parser.add_argument(
        '-mask', action='store_true', help='Also save mask images'
    )
    args = parser.parse_args()
    if args.image:
        display_single(args.image)
    elif args.src and args.dst:
        _process_directory(args.src, args.dst, args.mask)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
