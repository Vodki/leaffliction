import matplotlib
matplotlib.use("Agg")
import os  # noqa: E402, F401
import sys  # noqa: E402, F401
import tempfile  # noqa: E402, F401
import numpy as np  # noqa: E402
import cv2  # noqa: E402, F401
import pytest  # noqa: E402, F401


def make_img():
    """Image 100x100 BGR asymétrique pour tester les transforms."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:80, 20:80] = [128, 64, 32]
    img[40:60, 40:60] = [255, 200, 100]
    img[10, 10] = [255, 0, 0]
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


def test_save_augmentations_creates_files():
    from Augmentation import augment_image, save_augmentations
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "image (1).JPG")
        cv2.imwrite(path, make_img())
        augmented = augment_image(path)
        save_augmentations(path, augmented)
        suffixes = ["Flip", "Rotate", "Crop", "Distortion", "Blur", "Contrast"]
        for suffix in suffixes:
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


def _make_class(path, n):
    """Crée n vraies images JPG dans path."""
    os.makedirs(path, exist_ok=True)
    for i in range(n):
        cv2.imwrite(os.path.join(path, f"img{i}.JPG"), make_img())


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
    from Augmentation import balance_directory
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_class(os.path.join(tmpdir, "Plant_healthy"), 3)
        _make_class(os.path.join(tmpdir, "Plant_sick"), 1)
        balance_directory(tmpdir)
        total_after_first = _count_all(os.path.join(tmpdir, "Plant_sick"))
        balance_directory(tmpdir)
        sick_path = os.path.join(tmpdir, "Plant_sick")
        assert _count_all(sick_path) == total_after_first


def test_balance_directory_already_balanced():
    from Augmentation import balance_directory
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_class(os.path.join(tmpdir, "Plant_a"), 3)
        _make_class(os.path.join(tmpdir, "Plant_b"), 3)
        balance_directory(tmpdir)
        assert _count_all(os.path.join(tmpdir, "Plant_a")) == 3
        assert _count_all(os.path.join(tmpdir, "Plant_b")) == 3


def test_main_single_image_saves_files(monkeypatch):
    import matplotlib.pyplot as plt
    from Augmentation import main
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "image (1).JPG")
        cv2.imwrite(path, make_img())
        monkeypatch.setattr(sys, "argv", ["Augmentation.py", path])
        monkeypatch.setattr(plt, "show", lambda: None)
        main()
        suffixes = ["Flip", "Rotate", "Crop", "Distortion", "Blur", "Contrast"]
        for suffix in suffixes:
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
