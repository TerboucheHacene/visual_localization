import numpy as np
import pytest

from svl.utils.image import (
    compute_resized_dimensions,
    image_to_tensor,
    make_matching_plot,
)


def test_compute_resized_dimensions():
    assert compute_resized_dimensions(1000, 500, (800,)) == (800, 400)
    assert compute_resized_dimensions(500, 1000, (800,)) == (400, 800)
    assert compute_resized_dimensions(640, 480, (-1,)) == (640, 480)
    assert compute_resized_dimensions(640, 480, (320, 240)) == (320, 240)
    with pytest.raises(ValueError):
        compute_resized_dimensions(640, 480, ())
    with pytest.raises(ValueError):
        compute_resized_dimensions(640, 480, (0,))


def test_image_to_tensor_gray_and_bgr():
    gray = np.full((32, 48), 255, dtype=np.uint8)
    t3 = image_to_tensor(gray, "cpu", channels=3)
    assert tuple(t3.shape) == (1, 3, 32, 48)
    assert float(t3.max()) == pytest.approx(1.0)

    t1 = image_to_tensor(gray, "cpu", channels=1)
    assert tuple(t1.shape) == (1, 1, 32, 48)

    bgr = np.zeros((32, 48, 3), dtype=np.uint8)
    bgr[:, :, 2] = 255  # Red channel in BGR
    rgb_tensor = image_to_tensor(bgr, "cpu", channels=3, is_bgr=True)
    assert tuple(rgb_tensor.shape) == (1, 3, 32, 48)
    assert float(rgb_tensor[0, 0].mean()) == pytest.approx(1.0)
    assert float(rgb_tensor[0, 2].mean()) == pytest.approx(0.0)


def test_make_matching_plot_gray_and_color(tmp_path):
    img0 = np.full((64, 80), 100, dtype=np.uint8)
    img1 = np.full((80, 96, 3), 150, dtype=np.uint8)
    kpts0 = np.array([[10, 10], [20, 30]], dtype=np.float32)
    kpts1 = np.array([[15, 25], [40, 50]], dtype=np.float32)
    colors = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]])

    out_path = tmp_path / "match.jpg"
    canvas = make_matching_plot(
        img0,
        img1,
        kpts0,
        kpts1,
        kpts0,
        kpts1,
        colors,
        text="Match",
        path=out_path,
        show_keypoints=True,
        margin=10,
        small_text=["GT: a", "Pred: b"],
    )
    assert canvas.shape == (80, 80 + 10 + 96, 3)
    assert canvas.dtype == np.uint8
    assert out_path.exists()
