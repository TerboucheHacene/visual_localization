import logging
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import pytest
import rasterio

from svl.cli import download_tiles_main, run_localize
from svl.keypoint_pipeline.base import KeyPointDescriptor, KeyPointDetector
from svl.keypoint_pipeline.detection_and_description import GeneralKeypointAlgorithm
from svl.keypoint_pipeline.typing import ImageKeyPoints
from svl.localization.data import GeoDataProcessor
from svl.localization.drone_streamer import DroneImageStreamer
from svl.localization.map_reader import SatelliteMapReader
from svl.tms.data_structures import CameraModel, FlightZone, Tile
from svl.utils.io import JsonParser, YamlParser


def _write_gray_png(path: Path, shape=(128, 128), value: int = 128) -> None:
    img = np.full(shape, value, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_drone_image_streamer_with_and_without_gt(tmp_path: Path):
    # 1. With ground-truth CSV
    gt_dir = tmp_path / "queries_gt"
    gt_dir.mkdir()
    _write_gray_png(gt_dir / "frame_01.png", (64, 80), 50)
    _write_gray_png(gt_dir / "frame_02.png", (64, 80), 150)

    df = pd.DataFrame(
        [
            {
                "Filename": "frame_01.png",
                "Latitude": 60.404,
                "Longitude": 22.465,
                "Altitude": 120.0,
                "Gimball_Roll": 0.0,
                "Gimball_Yaw": 45.0,
                "Gimball_Pitch": -90.0,
                "Flight_Roll": 0.0,
                "Flight_Yaw": 40.0,
                "Flight_Pitch": 0.0,
            },
            {
                "Filename": "frame_02.png",
                "Latitude": 60.405,
                "Longitude": 22.466,
                "Altitude": 115.0,
                "Gimball_Roll": 0.0,
                "Gimball_Yaw": -30.0,
                "Gimball_Pitch": -89.0,
                "Flight_Roll": 0.0,
                "Flight_Yaw": -25.0,
                "Flight_Pitch": 0.0,
            },
        ]
    )
    df.to_csv(gt_dir / "metadata.csv", index=False)

    streamer = DroneImageStreamer(gt_dir, has_gt=True, logger=logging.getLogger("test"))
    assert len(streamer) == 2
    items = list(streamer)
    assert [it.name for it in items] == ["frame_01", "frame_02"]
    assert items[0].image.shape == (64, 80)
    assert items[0].geo_point.latitude == pytest.approx(60.404)
    assert items[0].camera_orientation.yaw == pytest.approx(45.0)
    assert items[1].drone_orientation.yaw == pytest.approx(-25.0)

    # Second iteration resets cursor cleanly
    assert len(list(streamer)) == 2

    # 2. Without ground-truth CSV
    no_gt_dir = tmp_path / "queries_no_gt"
    no_gt_dir.mkdir()
    _write_gray_png(no_gt_dir / "img_a.jpg", (48, 64), 90)
    _write_gray_png(no_gt_dir / "img_b.png", (48, 64), 180)
    (no_gt_dir / "notes.txt").write_text("ignored")

    streamer_no_gt = DroneImageStreamer(no_gt_dir, has_gt=False)
    assert len(streamer_no_gt) == 2
    no_gt_items = list(streamer_no_gt)
    assert [it.name for it in no_gt_items] == ["img_a", "img_b"]
    assert all(it.geo_point is None for it in no_gt_items)

    # __add__ combines two streamers
    combined = streamer_no_gt + DroneImageStreamer(gt_dir, has_gt=False)
    assert len(combined) == 4

    # Error guards
    with pytest.raises(FileNotFoundError):
        DroneImageStreamer(tmp_path / "does_not_exist")
    with pytest.raises(FileNotFoundError):
        DroneImageStreamer(no_gt_dir, has_gt=True)


def test_geo_data_processor_extract_and_save_cells_roundtrip(tmp_path: Path):
    tiles_dir = tmp_path / "tiles"
    tiles_dir.mkdir()
    t0 = Tile.from_lat_long(lat=60.405, long=22.464, zoom_level=18)

    # Create a 4x3 grid of 256x256 z=18 tiles
    for dx in range(4):
        for dy in range(3):
            t = Tile(x=t0.x + dx, y=t0.y + dy, zoom_level=18)
            _write_gray_png(
                tiles_dir / f"{t.file_name}.png",
                shape=(256, 256),
                value=(dx * 40 + dy * 30) % 255,
            )

    br_tile = Tile(x=t0.x + 3, y=t0.y + 2, zoom_level=18)
    fz = FlightZone(
        top_left_lat=t0.lat - 1e-5,
        top_left_long=t0.long + 1e-5,
        bottom_right_lat=br_tile.lat - 1e-5,
        bottom_right_long=br_tile.long + 1e-5,
    )

    out_dir = tmp_path / "cells_out"
    processor = GeoDataProcessor(database_path=tiles_dir, zoom_level=18, flight_zone=fz)
    processor.extract_and_save_cells(cell_size=3, cell_stride=2, output_folder=out_dir)

    meta_path = out_dir / "metadata.csv"
    images_dir = out_dir / "images"
    assert meta_path.exists()
    assert images_dir.is_dir()

    df = pd.read_csv(meta_path)
    assert list(df.columns) == SatelliteMapReader.COLUMN_NAMES
    assert len(df) == 4  # 2 x-windows ([0,3), [2,4)) x 2 y-windows ([0,3), [2,3))

    for _, row in df.iterrows():
        img_path = images_dir / row["Filename"]
        assert img_path.exists()
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        assert img is not None

    # Verify SatelliteMapReader loads the exported cells when metadata CSV is colocated
    (images_dir / "metadata.csv").write_text(meta_path.read_text())
    reader = SatelliteMapReader(
        db_path=images_dir,
        logger=logging.getLogger("test"),
        resize_size=None,
    )
    reader.initialize_db()
    reader.setup_db()
    assert len(reader) == 4
    assert reader.geo_metadata is not None
    assert reader.goe_metadata is reader.geo_metadata
    assert reader[0].top_left is not None
    assert reader[0].bottom_right is not None


def test_localize_cli_smoke(tmp_path: Path):
    map_dir = tmp_path / "map"
    query_dir = tmp_path / "query"
    out_dir = tmp_path / "out"
    map_dir.mkdir()
    query_dir.mkdir()

    _write_gray_png(map_dir / "sat_00.png", (200, 200), 100)
    pd.DataFrame(
        [
            {
                "Filename": "sat_00.png",
                "Top_left_lat": 60.405,
                "Top_left_lon": 22.460,
                "Bottom_right_lat": 60.403,
                "Bottom_right_long": 22.464,
            }
        ]
    ).to_csv(map_dir / "map.csv", index=False)

    _write_gray_png(query_dir / "q_00.png", (100, 100), 120)
    pd.DataFrame(
        [
            {
                "Filename": "q_00.png",
                "Latitude": 60.404,
                "Longitude": 22.462,
                "Altitude": 120.0,
                "Gimball_Roll": 0.0,
                "Gimball_Yaw": 0.0,
                "Gimball_Pitch": -90.0,
                "Flight_Roll": 0.0,
                "Flight_Yaw": 0.0,
                "Flight_Pitch": 0.0,
            }
        ]
    ).to_csv(query_dir / "photo_metadata.csv", index=False)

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
    sat_kpts = q_kpts + np.array([50.0, 50.0], dtype=np.float32)

    class _FakeSuperPoint:
        def __init__(self, config):
            self.config = config
            self._call = 0

        def detect_and_describe_keypoints(self, image: np.ndarray) -> ImageKeyPoints:
            pts = sat_kpts if self._call == 0 else q_kpts
            self._call += 1
            return ImageKeyPoints(
                keypoints=pts.copy(),
                descriptors=np.zeros((len(pts), 4), dtype=np.float32),
                scores=np.ones(len(pts), dtype=np.float32),
                image_size=[image.shape[0], image.shape[1]],
            )

    class _FakeSuperGlue:
        def __init__(self, config):
            self.config = config

        def match_keypoints(self, kp0: ImageKeyPoints, kp1: ImageKeyPoints):
            n = len(kp0)
            return np.arange(n, dtype=np.int32), np.full(n, 0.9, dtype=np.float32)

    with (
        patch("svl.cli.SuperPointAlgorithm", _FakeSuperPoint),
        patch("svl.cli.SuperGlueMatcher", _FakeSuperGlue),
    ):
        metrics = run_localize(
            [
                "--map-dir",
                str(map_dir),
                "--query-dir",
                str(query_dir),
                "--output-dir",
                str(out_dir),
                "--device",
                "cpu",
                "--map-resize",
                "0",
                "--processings",
            ]
        )

    assert metrics["num_matches"] == 1
    assert metrics["ratio_matches"] == pytest.approx(1.0)
    assert metrics["mae"] < 1.0
    assert (out_dir / "q_00_viz.jpg").exists()

    # Also verify --no-gt --no-viz runs cleanly
    with (
        patch("svl.cli.SuperPointAlgorithm", _FakeSuperPoint),
        patch("svl.cli.SuperGlueMatcher", _FakeSuperGlue),
    ):
        no_gt_metrics = run_localize(
            [
                "--map-dir",
                str(map_dir),
                "--query-dir",
                str(query_dir),
                "--device",
                "cpu",
                "--map-resize",
                "0",
                "--processings",
                "--no-gt",
                "--no-viz",
            ]
        )
    assert no_gt_metrics["num_matches"] == 1


def test_download_tiles_cli_smoke(tmp_path: Path):
    tile = Tile.from_lat_long(lat=60.404, long=22.465, zoom_level=18)
    tl = Tile(x=tile.x, y=tile.y, zoom_level=18)
    br = Tile(x=tile.x + 1, y=tile.y + 1, zoom_level=18)

    fz_cfg = tmp_path / "zone.yaml"
    YamlParser.dump(
        {
            "top_left_lat": tl.lat - 1e-5,
            "top_left_long": tl.long + 1e-5,
            "bottom_right_lat": br.lat - 1e-5,
            "bottom_right_long": br.long + 1e-5,
        },
        fz_cfg,
    )

    def _fake_download_tile(self, t: Tile, output_path):
        file_path = Path(self.format_file_path(t, output_path))
        img = np.full((256, 256, 3), 77, dtype=np.uint8)
        cv2.imwrite(str(file_path), img)

    out_dir = tmp_path / "dl_out"
    with patch("svl.tms.download.TileDownloader.download_tile", _fake_download_tile):
        download_tiles_main(
            [
                "--flight-zone-config",
                str(fz_cfg),
                "--zoom",
                "18",
                "--output-dir",
                str(out_dir),
                "--mosaic-format",
                "tif",
            ]
        )

    mosaic_tif = out_dir / "mosaic.tif"
    assert mosaic_tif.exists()
    assert len(list((out_dir / "tiles").glob("*.png"))) == 4
    with rasterio.open(mosaic_tif) as ds:
        assert ds.width == 512 and ds.height == 512 and ds.count == 3
        assert ds.transform.e < 0


def test_io_parsers_and_general_keypoint_algorithm(tmp_path: Path):
    yaml_path = tmp_path / "cam.yaml"
    json_path = tmp_path / "cam.json"
    cam_data = {
        "focal_length": 0.0045,
        "resolution_width": 4056,
        "resolution_height": 3040,
        "hfov_deg": 73.7,
    }
    YamlParser().dump(cam_data, yaml_path)
    JsonParser().dump(cam_data, json_path)

    cam_y = CameraModel.from_yaml(yaml_path)
    cam_j = CameraModel.from_json(json_path)
    assert cam_y.resolution == (4056, 3040)
    assert cam_j.hfov_deg == pytest.approx(73.7)

    class _Det(KeyPointDetector):
        def detect_keypoints(self, image: np.ndarray) -> np.ndarray:
            return np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)

    class _Desc(KeyPointDescriptor):
        def describe_keypoints(
            self, image: np.ndarray, keypoints: np.ndarray
        ) -> np.ndarray:
            return np.ones((len(keypoints), 8), dtype=np.float32)

    algo = GeneralKeypointAlgorithm(_Det(), _Desc())
    img = np.zeros((64, 64), dtype=np.uint8)
    kps = algo.detect_and_describe_keypoints(img)
    assert kps.keypoints.shape == (2, 2)
    assert kps.descriptors.shape == (2, 8)
    assert kps.image_size == [64, 64]
