import logging
from pathlib import Path

import numpy as np
import pytest

from svl.keypoint_pipeline.typing import ImageKeyPoints
from svl.localization.base import BasePipeline, PipelineConfig
from svl.localization.pipeline import Pipeline
from svl.tms.data_structures import DroneImage, GeoSatelliteImage
from svl.tms.schemas import GeoPoint, GpsCoordinate


class _DummyDetector:
    def __init__(self, kpts: np.ndarray) -> None:
        self._kpts = kpts

    def detect_and_describe_keypoints(self, image: np.ndarray) -> ImageKeyPoints:
        return ImageKeyPoints(
            keypoints=self._kpts.copy(),
            descriptors=np.zeros((len(self._kpts), 4), dtype=np.float32),
            scores=np.ones(len(self._kpts), dtype=np.float32),
            image_size=[image.shape[0], image.shape[1]],
        )


class _ScriptedMatcher:
    """Returns pre-scripted matches per satellite image index."""

    def __init__(self, scripted):
        self._scripted = scripted
        self._call = 0

    def match_keypoints(self, kp0: ImageKeyPoints, kp1: ImageKeyPoints):
        matches, conf = self._scripted[self._call]
        self._call += 1
        return matches, conf


def _make_sat_tile(name: str, kpts: np.ndarray, shape=(200, 200)) -> GeoSatelliteImage:
    sat = GeoSatelliteImage(
        image_path=Path(f"{name}.png"),
        top_left=GpsCoordinate(lat=60.405, long=22.460),
        bottom_right=GpsCoordinate(lat=60.403, long=22.464),
        image=np.zeros(shape, dtype=np.uint8),
        index=0,
    )
    sat.key_points = ImageKeyPoints(
        keypoints=kpts.copy(),
        descriptors=np.zeros((len(kpts), 4), dtype=np.float32),
        scores=np.ones(len(kpts), dtype=np.float32),
        image_size=[shape[0], shape[1]],
    )
    return sat


def _make_drone_image(shape=(100, 100)) -> DroneImage:
    return DroneImage(
        image_path=Path("query_0.jpg"),
        geo_point=GeoPoint(latitude=60.404, longitude=22.462, altitude=120.0),
        image=np.zeros(shape, dtype=np.uint8),
    )


def test_out_of_bounds_candidate_does_not_poison_or_overwrite_center():
    """Tile 0 is a valid match inside [0,1]; Tile 1 has more inliers but maps out of bounds.
    Tile 0 must remain the winner with its original center intact."""
    # 10 well-spread query points inside 100x100
    q_kpts = np.array(
        [
            [10, 10],
            [90, 10],
            [90, 90],
            [10, 90],
            [50, 50],
            [30, 70],
            [70, 30],
            [20, 50],
            [80, 50],
            [50, 20],
        ],
        dtype=np.float32,
    )

    # Tile 0: valid translation (+50, +50) -> query center (50,50) maps to (100,100) in 200x200 => (0.5, 0.5)
    # Use 6 exact correspondences
    sat0_kpts = q_kpts[:6] + np.array([50.0, 50.0], dtype=np.float32)
    matches0 = np.array([0, 1, 2, 3, 4, 5, -1, -1, -1, -1], dtype=np.int32)
    conf0 = np.full(10, 0.8, dtype=np.float32)

    # Tile 1: 10 exact correspondences, but shifted by (+500, +500) -> center (550, 550) out of [0, 1]!
    sat1_kpts = q_kpts + np.array([500.0, 500.0], dtype=np.float32)
    matches1 = np.arange(10, dtype=np.int32)
    conf1 = np.full(10, 0.95, dtype=np.float32)

    map_reader = [_make_sat_tile("sat_0", sat0_kpts), _make_sat_tile("sat_1", sat1_kpts)]
    pipeline = Pipeline(
        map_reader=map_reader,
        drone_streamer=[],
        detector=_DummyDetector(q_kpts),
        matcher=_ScriptedMatcher([(matches0, conf0), (matches1, conf1)]),
        config=PipelineConfig(min_inliers=4),
        query_processor=lambda x: x,
        logger=logging.getLogger("test"),
    )

    pred = pipeline.run_on_image(_make_drone_image())
    assert pred["is_match"] is True
    assert pred["matched_image"].name == "sat_0"
    assert pred["num_inliers"] == 6
    assert 0.45 <= pred["center"][0] <= 0.55
    assert 0.45 <= pred["center"][1] <= 0.55
    assert pred["distance"] is not None


def test_ranks_by_inliers_over_raw_matches():
    """Tile 0 has 12 raw matches (only 4 inliers + 8 outliers); Tile 1 has 8 raw matches (all 8 inliers).
    Tile 1 must win."""
    q_kpts = np.array(
        [
            [10, 10],
            [90, 10],
            [90, 90],
            [10, 90],
            [50, 50],
            [30, 70],
            [70, 30],
            [20, 50],
            [80, 50],
            [50, 20],
            [40, 40],
            [60, 60],
        ],
        dtype=np.float32,
    )
    # Tile 0: 4 clean + 8 wild outliers
    sat0_kpts = q_kpts.copy() + np.array([40.0, 40.0], dtype=np.float32)
    sat0_kpts[4:] = np.array(
        [
            [190, 5],
            [5, 195],
            [180, 180],
            [10, 170],
            [170, 10],
            [12, 12],
            [195, 120],
            [120, 5],
        ],
        dtype=np.float32,
    )
    matches0 = np.arange(12, dtype=np.int32)
    conf0 = np.full(12, 0.9, dtype=np.float32)

    # Tile 1: 8 clean correspondences
    sat1_kpts = q_kpts[:8] + np.array([50.0, 50.0], dtype=np.float32)
    matches1 = np.array([0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1, -1], dtype=np.int32)
    conf1 = np.full(12, 0.85, dtype=np.float32)

    map_reader = [
        _make_sat_tile("sat_noisy", sat0_kpts),
        _make_sat_tile("sat_clean", sat1_kpts),
    ]
    pipeline = Pipeline(
        map_reader=map_reader,
        drone_streamer=[],
        detector=_DummyDetector(q_kpts),
        matcher=_ScriptedMatcher([(matches0, conf0), (matches1, conf1)]),
        config=PipelineConfig(min_inliers=4),
        query_processor=lambda x: x,
        logger=logging.getLogger("test"),
    )

    pred = pipeline.run_on_image(_make_drone_image())
    assert pred["is_match"] is True
    assert pred["matched_image"].name == "sat_clean"
    assert pred["num_inliers"] == 8


def test_geometry_validation_and_guards():
    bp = BasePipeline(
        map_reader=None,
        drone_streamer=None,
        detector=None,
        matcher=None,
        config=PipelineConfig(
            check_homography_geometry=True,
            min_area_ratio=0.02,
            max_area_ratio=2.0,
            max_edge_ratio=5.0,
        ),
        query_processor=None,
        logger=logging.getLogger("test"),
    )

    # Valid convex square (100x100 inside 200x200 => area ratio 0.25)
    valid_rect = np.float32([[50, 50], [50, 150], [150, 150], [150, 50]]).reshape(
        -1, 1, 2
    )
    assert bp.is_valid_homography_polygon(valid_rect, (200, 200)) is True

    # Self-intersecting bow-tie (non-convex)
    bowtie = np.float32([[50, 50], [150, 150], [50, 150], [150, 50]]).reshape(-1, 1, 2)
    assert bp.is_valid_homography_polygon(bowtie, (200, 200)) is False

    # Collapsed zero-area polygon
    degenerate = np.float32([[50, 50], [50, 50], [50, 50], [50, 50]]).reshape(-1, 1, 2)
    assert bp.is_valid_homography_polygon(degenerate, (200, 200)) is False
    with pytest.raises(ValueError):
        bp.compute_center(degenerate)

    # Extreme aspect ratio (10x100 => edge ratio 10 > 5)
    skinny = np.float32([[50, 50], [50, 150], [60, 150], [60, 50]]).reshape(-1, 1, 2)
    assert bp.is_valid_homography_polygon(skinny, (200, 200)) is False

    # Empty metrics guard
    metrics = bp.compute_metrics([])
    assert metrics["num_matches"] == 0
    assert metrics["ratio_matches"] == 0.0


def test_compute_center_matches_projective_homography_center():
    """Diagonal intersection equals H((w-1)/2, (h-1)/2) even under strong perspective tilt."""
    import cv2

    bp = BasePipeline(
        map_reader=None,
        drone_streamer=None,
        detector=None,
        matcher=None,
        config=PipelineConfig(),
        query_processor=None,
        logger=logging.getLogger("test"),
    )
    h, w = 600, 800
    H = np.array(
        [[0.85, 0.12, 120.0], [-0.08, 0.90, 90.0], [3.5e-4, -2.5e-4, 1.0]],
        dtype=np.float64,
    )
    corners = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(
        -1, 1, 2
    )
    dst = cv2.perspectiveTransform(corners, H)
    expected = cv2.perspectiveTransform(
        np.float32([[[(w - 1) / 2.0, (h - 1) / 2.0]]]), H
    )[0, 0]
    cx, cy = bp.compute_center(dst)
    assert abs(cx - expected[0]) <= 1.0
    assert abs(cy - expected[1]) <= 1.0
