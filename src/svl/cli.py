"""Command-line entry points for SVL localization and TMS tile downloading."""

import argparse
import logging
from pathlib import Path
from pprint import pprint
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import torch

from svl.keypoint_pipeline.base import CombinedKeyPointAlgorithm
from svl.keypoint_pipeline.detection_and_description import (
    ALIKEDAlgorithm,
    DeDoDeAlgorithm,
    DISKAlgorithm,
    XFeatAlgorithm,
)
from svl.keypoint_pipeline.matcher import LightGlueMatcher
from svl.keypoint_pipeline.typing import (
    ALIKEDConfig,
    DeDoDeConfig,
    DISKConfig,
    LightGlueConfig,
    XFeatConfig,
)
from svl.localization.base import PipelineConfig
from svl.localization.drone_streamer import DroneImageStreamer
from svl.localization.map_reader import SatelliteMapReader
from svl.localization.pipeline import Pipeline
from svl.localization.preprocessing import QueryProcessor
from svl.tms.data_structures import CameraModel, FlightZone
from svl.tms.download import FlightZoneDownloader, TileDownloader


def resolve_device(device: str) -> str:
    """Resolve ``"auto"`` to ``"cuda"`` when available, else ``"cpu"``."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _build_detector_and_feature_name(
    args: argparse.Namespace, device: str
) -> Tuple[CombinedKeyPointAlgorithm, str]:
    """Instantiate the selected Kornia local feature extractor and matching LightGlue key."""
    if args.detector == "aliked":
        detector: CombinedKeyPointAlgorithm = ALIKEDAlgorithm(
            ALIKEDConfig(
                device=device,
                model_name=args.aliked_model,
                max_keypoints=args.max_keypoints,
                detection_threshold=args.detection_threshold,
                nms_radius=args.nms_radius,
            )
        )
        return detector, "aliked"
    if args.detector == "disk":
        detector = DISKAlgorithm(
            DISKConfig(
                device=device,
                max_keypoints=args.max_keypoints if args.max_keypoints > 0 else None,
            )
        )
        return detector, "disk"
    if args.detector == "xfeat":
        detector = XFeatAlgorithm(
            XFeatConfig(
                device=device,
                max_keypoints=args.max_keypoints if args.max_keypoints > 0 else 4096,
                detection_threshold=args.detection_threshold,
            )
        )
        return detector, "xfeat"
    if args.detector == "dedode":
        detector = DeDoDeAlgorithm(
            DeDoDeConfig(
                device=device,
                max_keypoints=args.max_keypoints if args.max_keypoints > 0 else 2048,
            )
        )
        return detector, "dedodeg"
    raise ValueError(f"Unsupported detector '{args.detector}'.")


def build_localize_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for visual localization."""
    parser = argparse.ArgumentParser(
        description="Run SVL visual localization on a drone query folder against a satellite map."
    )
    parser.add_argument(
        "--map-dir",
        type=Path,
        default=Path("data/map"),
        help="Directory containing satellite map images and metadata CSV.",
    )
    parser.add_argument(
        "--query-dir",
        type=Path,
        default=Path("data/query"),
        help="Directory containing drone query images (and optional GT metadata CSV).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/output"),
        help="Directory to write match visualizations.",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Disable saving match visualization images.",
    )
    parser.add_argument(
        "--no-gt",
        action="store_true",
        help="Run without ground-truth CSV metadata in the query folder.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Inference device for Kornia feature extraction and LightGlue matching (default: auto).",
    )
    parser.add_argument(
        "--color-mode",
        choices=["grayscale", "rgb"],
        default="grayscale",
        help="Image loading mode for map and query imagery (default: grayscale).",
    )
    parser.add_argument(
        "--map-resize",
        type=int,
        default=800,
        help="Resize longest edge of satellite map images (0 disables resizing).",
    )
    parser.add_argument(
        "--processings",
        nargs="*",
        default=["resize", "warp"],
        choices=["resize", "warp"],
        help="Query preprocessing steps to apply in order (default: resize warp).",
    )
    parser.add_argument(
        "--satellite-resolution",
        type=float,
        default=0.2486,
        help="Satellite map ground sampling distance in m/px for GSD-matched resizing.",
    )
    parser.add_argument(
        "--query-size",
        type=int,
        default=None,
        help="Optional fixed query resize target (overrides GSD-matched scaling when set).",
    )
    parser.add_argument(
        "--focal-length-mm",
        type=float,
        default=4.5,
        help="Camera focal length in millimeters (default: 4.5).",
    )
    parser.add_argument(
        "--resolution-width",
        type=int,
        default=4056,
        help="Native query image width in pixels (default: 4056).",
    )
    parser.add_argument(
        "--resolution-height",
        type=int,
        default=3040,
        help="Native query image height in pixels (default: 3040).",
    )
    parser.add_argument(
        "--hfov-deg",
        type=float,
        default=73.7,
        help="Camera horizontal field of view in degrees (default: 73.7).",
    )
    parser.add_argument(
        "--yaw-source",
        choices=["gimbal", "flight"],
        default="gimbal",
        help="Orientation source for north-up warping (default: gimbal).",
    )
    parser.add_argument(
        "--yaw-offset-deg",
        type=float,
        default=0.0,
        help="Constant yaw offset in degrees added during warping (default: 0.0).",
    )
    parser.add_argument(
        "--min-inliers",
        type=int,
        default=8,
        help="Minimum RANSAC homography inliers required for a valid match (default: 8).",
    )
    parser.add_argument(
        "--max-area-ratio",
        type=float,
        default=2.5,
        help="Maximum allowed projected polygon / satellite image area ratio (default: 2.5).",
    )
    parser.add_argument(
        "--disable-geometry-check",
        action="store_true",
        help="Disable homography polygon convexity/area/edge-ratio checks.",
    )
    parser.add_argument(
        "--detector",
        choices=["aliked", "disk", "xfeat", "dedode"],
        default="aliked",
        help="Kornia local feature extractor paired with LightGlue (default: aliked).",
    )
    parser.add_argument(
        "--aliked-model",
        choices=["aliked-n16rot", "aliked-n16"],
        default="aliked-n16rot",
        help="ALIKED pretrained checkpoint variant (default: aliked-n16rot).",
    )
    parser.add_argument(
        "--nms-radius",
        type=int,
        default=2,
        help="ALIKED non-maximum suppression radius (default: 2).",
    )
    parser.add_argument(
        "--detection-threshold",
        type=float,
        default=0.05,
        help="Keypoint detection threshold for ALIKED/XFeat (default: 0.05).",
    )
    parser.add_argument(
        "--max-keypoints",
        type=int,
        default=2048,
        help="Maximum number of keypoints per image (-1 for unlimited, default: 2048).",
    )
    parser.add_argument(
        "--match-threshold",
        type=float,
        default=0.5,
        help="LightGlue match confidence filter threshold (default: 0.5).",
    )
    parser.add_argument(
        "--depth-confidence",
        type=float,
        default=0.95,
        help="LightGlue early-stopping depth confidence (-1 disables, default: 0.95).",
    )
    parser.add_argument(
        "--width-confidence",
        type=float,
        default=0.99,
        help="LightGlue point-pruning width confidence (-1 disables, default: 0.99).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level (default: INFO).",
    )
    return parser


def run_localize(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Run the visual localization pipeline from CLI arguments and return metrics."""
    parser = build_localize_parser()
    args = parser.parse_args(argv)

    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(
        format=log_format,
        level=getattr(logging, args.log_level),
        datefmt="%H:%M:%S",
    )

    device = resolve_device(args.device)
    logging.getLogger(__name__).info(
        f"Running SVL localization with {args.detector}+LightGlue on device: {device}"
    )

    detector, lg_features = _build_detector_and_feature_name(args, device)
    matcher = LightGlueMatcher(
        LightGlueConfig(
            device=device,
            features=lg_features,
            filter_threshold=args.match_threshold,
            depth_confidence=args.depth_confidence,
            width_confidence=args.width_confidence,
        )
    )

    cv2_read_mode = (
        cv2.IMREAD_COLOR if args.color_mode == "rgb" else cv2.IMREAD_GRAYSCALE
    )
    resize_size = (args.map_resize,) if args.map_resize > 0 else None
    map_reader = SatelliteMapReader(
        db_path=args.map_dir,
        resize_size=resize_size,
        cv2_read_mode=cv2_read_mode,
        logger=logging.getLogger("svl.SatelliteMapReader"),
    )
    map_reader.initialize_db()
    map_reader.setup_db()
    if resize_size is not None:
        map_reader.resize_db_images()
    map_reader.describe_db_images(detector)

    has_gt = not args.no_gt
    streamer = DroneImageStreamer(
        image_folder=args.query_dir,
        has_gt=has_gt,
        cv2_read_mode=cv2_read_mode,
        logger=logging.getLogger("svl.DroneImageStreamer"),
    )

    camera_model = CameraModel(
        focal_length=args.focal_length_mm / 1000.0,
        resolution_width=args.resolution_width,
        resolution_height=args.resolution_height,
        hfov_deg=args.hfov_deg,
    )
    query_size = (args.query_size,) if args.query_size is not None else None
    query_processor = QueryProcessor(
        processings=args.processings,
        size=query_size,
        camera_model=camera_model,
        satellite_resolution=args.satellite_resolution if query_size is None else None,
        yaw_source=args.yaw_source,
        yaw_offset_deg=args.yaw_offset_deg,
    )

    pipeline_config = PipelineConfig(
        min_inliers=args.min_inliers,
        check_homography_geometry=not args.disable_geometry_check,
        max_area_ratio=args.max_area_ratio,
    )
    pipeline = Pipeline(
        map_reader=map_reader,
        drone_streamer=streamer,
        detector=detector,
        matcher=matcher,
        query_processor=query_processor,
        config=pipeline_config,
        logger=logging.getLogger("svl.Pipeline"),
    )

    output_path: Optional[Path] = None
    if not args.no_viz:
        output_path = args.output_dir
        output_path.mkdir(parents=True, exist_ok=True)

    preds = pipeline.run(output_path=output_path)
    if has_gt:
        metrics = pipeline.compute_metrics(preds)
    else:
        num_matches = sum(int(bool(p["is_match"])) for p in preds)
        metrics = {
            "num_matches": num_matches,
            "ratio_matches": num_matches / len(preds) if preds else 0.0,
        }
    pprint(metrics)
    return metrics


def localize_main(argv: Optional[Sequence[str]] = None) -> None:
    """Console entry point for visual localization."""
    run_localize(argv)


def build_download_tiles_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for TMS tile & mosaic downloading."""
    parser = argparse.ArgumentParser(
        description="Download satellite tiles and/or a geo-referenced mosaic from a TMS server."
    )
    parser.add_argument(
        "--flight-zone-config",
        type=Path,
        default=None,
        help="Optional YAML or JSON file defining top_left/bottom_right lat/long.",
    )
    parser.add_argument("--top-left-lat", type=float, default=None)
    parser.add_argument("--top-left-lon", type=float, default=None)
    parser.add_argument("--bottom-right-lat", type=float, default=None)
    parser.add_argument("--bottom-right-lon", type=float, default=None)
    parser.add_argument(
        "--zoom",
        type=int,
        default=18,
        help="Web Mercator zoom level (default: 18).",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="https://mt.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        help="TMS URL template containing {x}, {y}, {z} (and optionally {api_key}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/downloaded_tiles"),
        help="Output directory for downloaded tiles and mosaic.",
    )
    parser.add_argument(
        "--mosaic-format",
        choices=FlightZoneDownloader.AVAILABLE_FORMATS,
        default="tif",
        help="Mosaic output format (default: tif).",
    )
    parser.add_argument(
        "--img-format",
        type=str,
        default="png",
        help="Individual tile image format (default: png).",
    )
    parser.add_argument(
        "--channels",
        type=int,
        choices=[1, 3],
        default=3,
        help="Number of channels to decode (3 for RGB, 1 for grayscale).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional TMS API key.",
    )
    parser.add_argument(
        "--tiles-only",
        action="store_true",
        help="Download individual tiles only without stitching a mosaic.",
    )
    return parser


def _load_flight_zone(args: argparse.Namespace) -> FlightZone:
    if args.flight_zone_config is not None:
        cfg_path: Path = args.flight_zone_config
        suffix = cfg_path.suffix.lower()
        if suffix in (".yaml", ".yml"):
            return FlightZone.from_yaml(cfg_path)
        if suffix == ".json":
            return FlightZone.from_json(cfg_path)
        raise ValueError(
            f"Unsupported flight-zone config format '{suffix}'; expected .yaml, .yml, or .json."
        )

    coords = (
        args.top_left_lat,
        args.top_left_lon,
        args.bottom_right_lat,
        args.bottom_right_lon,
    )
    if any(c is None for c in coords):
        raise ValueError(
            "Provide either --flight-zone-config or all four corner flags: "
            "--top-left-lat, --top-left-lon, --bottom-right-lat, --bottom-right-lon."
        )
    return FlightZone(
        top_left_lat=args.top_left_lat,
        top_left_long=args.top_left_lon,
        bottom_right_lat=args.bottom_right_lat,
        bottom_right_long=args.bottom_right_lon,
    )


def download_tiles_main(argv: Optional[Sequence[str]] = None) -> None:
    """Download TMS tiles (and optionally a mosaic/GeoTIFF) from CLI arguments."""
    parser = build_download_tiles_parser()
    args = parser.parse_args(argv)

    flight_zone = _load_flight_zone(args)
    tile_downloader = TileDownloader(
        url=args.url,
        channels=args.channels,
        api_key=args.api_key,
        img_format=args.img_format,
    )
    zone_downloader = FlightZoneDownloader(
        tile_downloader=tile_downloader,
        flight_zone=flight_zone,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.tiles_only:
        zone_downloader.download_flight_zone(
            zoom_level=args.zoom, output_path=args.output_dir
        )
    else:
        zone_downloader.download_tiles_and_save_as_mosaic(
            zoom_level=args.zoom,
            output_path=args.output_dir,
            mosaic_format=args.mosaic_format,
        )
