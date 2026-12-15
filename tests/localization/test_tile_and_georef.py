import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import rasterio

from svl.keypoint_pipeline.typing import ImageKeyPoints
from svl.localization.data import GeoDataProcessor
from svl.localization.map_reader import MosaicSatelliteMapReader, TileSatelliteMapReader
from svl.localization.tile_pipeline import TilePipeline
from svl.tms.data_structures import FlightZone, Tile, TileImage
from svl.tms.download import FlightZoneDownloader, TileDownloader
from svl.tms.geo import haversine_distance
from svl.tms.schemas import GpsCoordinate


def test_tile_pipeline_compute_geo_pose_southward_latitude():
    tile = Tile.from_lat_long(lat=60.404, long=22.465, zoom_level=18)
    ti = TileImage(tile=tile, image_path=Path(f"{tile.file_name}.png"))
    tp = TilePipeline(None, None, None, None, None, None, logging.getLogger("test"))
    br = tile.bottom_right_corner

    for cx, cy in [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.25, 0.75)]:
        pred = tp.compute_geo_pose(ti, (cx, cy))
        expected = GpsCoordinate(
            lat=tile.lat + cy * (br.lat - tile.lat),
            long=tile.long + cx * (br.long - tile.long),
        )
        assert haversine_distance(expected, pred) * 1000.0 < 1e-6
        # Increasing y must move south (latitude strictly <= top_left.lat)
        assert br.lat - 1e-12 <= pred.lat <= tile.lat + 1e-12
        assert tile.long - 1e-12 <= pred.long <= br.long + 1e-12


def test_tile_reader_build_db_and_mosaic_image_size(tmp_path: Path):
    # Create a 2x3 grid of z=18 tiles (non-square so H != W catches swaps!)
    t0 = Tile.from_lat_long(lat=60.405, long=22.464, zoom_level=18)
    for dx in range(2):
        for dy in range(3):
            t = Tile(x=t0.x + dx, y=t0.y + dy, zoom_level=18)
            img = np.full((256, 256), (dx * 50 + dy * 30) % 255, dtype=np.uint8)
            cv2.imwrite(str(tmp_path / f"{t.file_name}.png"), img)

    reader = TileSatelliteMapReader(
        db_path=tmp_path,
        zoom_level=18,
        logger=logging.getLogger("test"),
        flight_zone=None,
    )
    reader.initialize_db()
    reader.setup_db()

    assert len(reader) == 6
    br_tile = Tile(x=t0.x + 1, y=t0.y + 2, zoom_level=18)
    assert abs(reader.flight_zone.top_left_lat - t0.lat) < 1e-9
    assert abs(reader.flight_zone.top_left_long - t0.long) < 1e-9
    assert (
        abs(reader.flight_zone.bottom_right_lat - br_tile.bottom_right_corner.lat) < 1e-9
    )
    assert (
        abs(reader.flight_zone.bottom_right_long - br_tile.bottom_right_corner.long)
        < 1e-9
    )

    # Verify MosaicSatelliteMapReader sets image_size as [H, W] = [768, 512]
    class _DummyAlgo:
        def detect_and_describe_keypoints(self, image: np.ndarray) -> ImageKeyPoints:
            return ImageKeyPoints(
                keypoints=np.zeros((1, 2), dtype=np.float32),
                descriptors=np.zeros((1, 4), dtype=np.float32),
                scores=np.ones(1, dtype=np.float32),
                image_size=[image.shape[0], image.shape[1]],
            )

    mosaic_reader = MosaicSatelliteMapReader(
        db_path=tmp_path,
        zoom_level=18,
        logger=logging.getLogger("test"),
        flight_zone=None,
    )
    mosaic_reader.initialize_db()
    mosaic_reader.setup_db()
    mosaic = mosaic_reader.construct_mosaic(_DummyAlgo())
    assert mosaic.image.shape == (768, 512)
    assert mosaic.key_points.image_size == [768, 512]


def test_geo_data_processor_cells_and_metadata(tmp_path: Path):
    # Create a 4x3 grid of z=18 tiles so grid_size=3, stride=2 has a partial edge cell (2x3 / 1x3)
    t0 = Tile.from_lat_long(lat=60.405, long=22.464, zoom_level=18)
    for dx in range(4):
        for dy in range(3):
            t = Tile(x=t0.x + dx, y=t0.y + dy, zoom_level=18)
            img = np.full((256, 256), 120, dtype=np.uint8)
            cv2.imwrite(str(tmp_path / f"{t.file_name}.png"), img)

    br_tile = Tile(x=t0.x + 3, y=t0.y + 2, zoom_level=18)
    # Inset slightly inside top-left and bottom-right tiles so FlightZone maps to exact 4x3 grid
    fz = FlightZone(
        top_left_lat=t0.lat - 1e-5,
        top_left_long=t0.long + 1e-5,
        bottom_right_lat=br_tile.lat - 1e-5,
        bottom_right_long=br_tile.long + 1e-5,
    )
    gdp = GeoDataProcessor(database_path=tmp_path, zoom_level=18, flight_zone=fz)
    cell_images, metadata = gdp.generate_cell_images(grid_size=3, stride=2)

    # First cell covers tiles x in [0,3), y in [0,3) -> 3x3 = (768, 768)
    assert cell_images[0].shape == (768, 768)
    tl0 = Tile(x=t0.x, y=t0.y, zoom_level=18)
    br0 = Tile(x=t0.x + 2, y=t0.y + 2, zoom_level=18).bottom_right_corner
    assert abs(metadata[0]["Top_left_lat"] - tl0.lat) < 1e-9
    assert abs(metadata[0]["Top_left_lon"] - tl0.long) < 1e-9
    assert abs(metadata[0]["Bottom_right_lat"] - br0.lat) < 1e-9
    assert abs(metadata[0]["Bottom_right_long"] - br0.long) < 1e-9

    # Second cell covers x in [2,4), y in [0,3) -> 2x3 = (768, 512) (no zero padding!)
    assert cell_images[1].shape == (768, 512)


def test_downloader_fixes_headers_mosaic_size_channels_and_geotiff(tmp_path: Path):
    td = TileDownloader(
        url="https://example.com/{z}/{x}/{y}.png",
        channels=1,
        headers={"User-Agent": "svl-test"},
    )
    tile = Tile.from_lat_long(lat=60.404, long=22.465, zoom_level=18)

    # 1. Verify download_tile passes headers
    mock_resp = MagicMock(status_code=200, content=b"fake-png")
    with patch("svl.tms.download.requests.get", return_value=mock_resp) as mock_get:
        td.download_tile(tile, str(tmp_path))
        _, kwargs = mock_get.call_args
        assert kwargs.get("headers") == {"User-Agent": "svl-test"}

    # 2. Verify calculate_mosaic_size works without TypeError
    tl = Tile(x=tile.x, y=tile.y, zoom_level=18)
    br = Tile(x=tile.x + 1, y=tile.y + 1, zoom_level=18)
    fz = FlightZone(
        top_left_lat=tl.lat - 1e-5,
        top_left_long=tl.long + 1e-5,
        bottom_right_lat=br.lat - 1e-5,
        bottom_right_long=br.long + 1e-5,
    )
    fzd = FlightZoneDownloader(td, fz)
    assert fzd.calculate_mosaic_size(zoom_level=18) == (2, 2)

    # 3. Verify 1-channel mosaic download and north-up GeoTIFF export
    dummy_gray = np.full((256, 256), 42, dtype=np.uint8)
    with patch.object(td, "download_tile_as_image", return_value=dummy_gray):
        mosaic = fzd.download_flight_zone_as_mosaic(zoom_level=18)
        assert mosaic.shape == (512, 512)

    tif_path = str(tmp_path / "north_up.tif")
    fzd.save_mosaic_as_geo_tiff(mosaic, tif_path, zoom_level=18)
    with rasterio.open(tif_path) as ds:
        assert ds.count == 1
        assert ds.width == 512 and ds.height == 512
        assert ds.transform.e < 0  # north-up!
        lon0, lat0 = ds.transform * (0, 0)
        lon1, lat1 = ds.transform * (512, 512)
        assert abs(lat0 - tl.lat) < 1e-9
        assert abs(lon0 - tl.long) < 1e-9
        assert abs(lat1 - br.bottom_right_corner.lat) < 1e-9
        assert abs(lon1 - br.bottom_right_corner.long) < 1e-9
