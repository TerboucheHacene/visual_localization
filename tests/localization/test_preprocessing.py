from pathlib import Path

import numpy as np
import pytest

from svl.localization.preprocessing import QueryProcessor
from svl.tms.data_structures import CameraModel, DroneImage
from svl.tms.schemas import GeoPoint, Orientation


def test_compute_resize_shape_returns_width_height():
    cam = CameraModel(
        focal_length=4.5 / 1000,
        resolution_width=4056,
        resolution_height=3040,
        hfov_deg=73.7,
    )
    qp = QueryProcessor(
        processings=["resize"],
        camera_model=cam,
        satellite_resolution=0.2486,
    )
    new_w, new_h = qp.compute_resize_shape(
        cam, altitude=120.0, satellite_resolution=0.2486
    )
    # Must preserve landscape 4:3 aspect ratio (width > height) for cv2.resize
    assert new_w > new_h
    assert abs((new_w / new_h) - (4056 / 3040)) < 0.01

    # End-to-end resize_image produces NumPy shape (H, W) with W == new_w, H == new_h
    dummy = DroneImage(
        image_path=Path("q.jpg"),
        geo_point=GeoPoint(latitude=60.4, longitude=22.46, altitude=120.0),
        image=np.zeros((3040, 4056), dtype=np.uint8),
    )
    out = qp(dummy)
    assert out.image.shape == (new_h, new_w)


def test_warp_image_uses_gimbal_yaw_and_rotates_clockwise():
    # Create asymmetric 100x200 (H=100, W=200) image with a bright marker at top-center (x=100, y=10)
    img = np.zeros((100, 200), dtype=np.uint8)
    img[5:15, 95:105] = 255

    # Gimbal yaw = +90 deg (looking East); rotating CW by 90 deg moves top-center to right-center!
    # Flight yaw = 0 deg (different from gimbal yaw to verify gimbal is NOT canceled out)
    query = DroneImage(
        image_path=Path("q.jpg"),
        geo_point=GeoPoint(latitude=60.4, longitude=22.46, altitude=120.0),
        camera_orientation=Orientation(roll=0.0, pitch=-90.0, yaw=90.0),
        drone_orientation=Orientation(roll=0.0, pitch=0.0, yaw=0.0),
        image=img,
    )
    qp = QueryProcessor(processings=["warp"], yaw_source="gimbal", yaw_offset_deg=0.0)
    warped = qp(query).image

    # 90-degree rotation swaps (H=100, W=200) -> (H=200, W=100)
    assert warped.shape == (200, 100)
    ys, xs = np.where(warped > 128)
    assert len(xs) > 0
    # Top-center (y=10, x=100) rotated 90 deg CW lands near right-center (x ~ 90, y ~ 100)
    assert xs.mean() > 80
    assert 85 < ys.mean() < 115


def test_warp_image_invalid_yaw_source_raises():
    with pytest.raises(ValueError):
        QueryProcessor(processings=["warp"], yaw_source="invalid")
