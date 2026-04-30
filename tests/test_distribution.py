import matplotlib
matplotlib.use("Agg")  # set before any matplotlib.pyplot import
import os  # noqa: E402
import tempfile  # noqa: E402
import pytest  # noqa: E402


def test_count_images_basic():
    with tempfile.TemporaryDirectory() as tmpdir:
        class_a = os.path.join(tmpdir, "Apple_Black_rot")
        class_b = os.path.join(tmpdir, "Grape_Esca")
        os.makedirs(class_a)
        os.makedirs(class_b)
        for i in range(3):
            with open(os.path.join(class_a, f"img{i}.jpg"), "w"):
                pass
        for i in range(5):
            with open(os.path.join(class_b, f"img{i}.jpg"), "w"):
                pass

        from Distribution import count_images
        result = count_images(tmpdir)
        assert result == {"Apple_Black_rot": 3, "Grape_Esca": 5}


def test_count_images_missing_dir():
    from Distribution import count_images
    with pytest.raises(SystemExit):
        count_images("/nonexistent/path/xyz_abc")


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
