import logging
from abc import ABC
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Dict,
    Generic,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    TypeVar,
    Union,
)

import cv2
import numpy as np
from tqdm import tqdm

from svl.keypoint_pipeline.base import CombinedKeyPointAlgorithm, KeyPointMatcher
from svl.keypoint_pipeline.typing import ImageKeyPoints
from svl.localization.drone_streamer import DroneImageStreamer
from svl.localization.preprocessing import QueryProcessor
from svl.tms.data_structures import DroneImage
from svl.tms.schemas import GpsCoordinate
from svl.utils.image import compute_resized_dimensions


class MapItemProtocol(Protocol):
    @property
    def image_path(self) -> Union[str, Path]: ...

    image: Optional[np.ndarray]
    size: Optional[Tuple[int, int]]
    key_points: Optional[ImageKeyPoints]
    name: str


MapItemT = TypeVar("MapItemT", bound=MapItemProtocol)


@dataclass
class BaseMapReaderItem:
    image_path: Path
    image: Optional[np.ndarray] = None
    size: Optional[Tuple[int, int]] = None
    key_points: Optional[ImageKeyPoints] = None
    name: str = field(init=False)

    def __post_init__(self) -> None:
        self.name = self.image_path.stem


@dataclass
class PipelineConfig:
    homography_method: int = cv2.RANSAC
    homography_threshold: float = 5.0
    homography_confidence: float = 0.995
    homography_max_iter: int = 2000
    min_inliers: int = 8
    check_homography_geometry: bool = True
    min_area_ratio: float = 0.02
    max_area_ratio: float = 2.0
    max_edge_ratio: float = 5.0


class BaseMapReader(ABC, Generic[MapItemT]):
    """Base class for reading and processing map images.

    Parameters
    ----------
    db_path : Union[str, Path]
        Path to the directory containing the images
    logger : logging.Logger
        Logger object
    resize_size : Optional[Sequence[int]], optional
        Size to resize the images to, by default None
    cv2_read_mode : int, optional
        OpenCV read mode, by default cv2.IMREAD_COLOR
    """

    IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]

    def __init__(
        self,
        db_path: Union[str, Path],
        logger: logging.Logger,
        resize_size: Optional[Sequence[int]] = None,
        cv2_read_mode: int = cv2.IMREAD_COLOR,
    ) -> None:
        resolved_path = db_path if isinstance(db_path, Path) else Path(db_path)
        if not resolved_path.exists():
            raise FileNotFoundError(f"Database path not found at {resolved_path}")
        if not resolved_path.is_dir():
            raise NotADirectoryError(
                f"Database path is not a directory at {resolved_path}"
            )
        self.db_path = resolved_path
        self.cv2_read_mode = cv2_read_mode
        self.resize_size = resize_size
        self.logger = logger
        self._initialize_db()

    def _initialize_db(self) -> None:
        """Initialize the image database."""
        self._image_db: List[MapItemT] = []
        self._num_images: int = 0
        self._is_loaded: bool = False
        self._is_described: bool = False

    @property
    def image_names(self) -> List[str]:
        """List of image names in the database."""
        return [image.name for image in self._image_db]

    def __len__(self) -> int:
        """Number of images in the database."""
        return self._num_images

    def __getitem__(self, key: Any) -> MapItemT:
        """Get image item from the database.

        Parameters
        ----------
        key : Union[int, str]
            Index or name of the image. If key is an integer, it returns the image at
            that index. If key is a string, it returns the image with that name.

        Returns
        -------
        MapItemT
            Image item from the database
        """
        if isinstance(key, int):
            if key < 0 or key >= len(self._image_db):
                raise IndexError("Index out of range")
            return self._image_db[key]
        if isinstance(key, str):
            for img_item in self._image_db:
                if img_item.name == key:
                    return img_item
            raise KeyError(f"Image with name {key} not found in the database")
        raise KeyError("Key must be either an integer or a string")

    def read(self, image_path: Union[str, Path]) -> np.ndarray:
        """Read image from file.

        Parameters
        ----------
        image_path : Union[str, Path]
            Path to the image file

        Returns
        -------
        np.ndarray
            Image array
        """
        resolved_path = image_path if isinstance(image_path, Path) else Path(image_path)
        if not resolved_path.exists():
            raise FileNotFoundError(f"Image file not found at {resolved_path}")

        img = cv2.imread(str(resolved_path), self.cv2_read_mode)
        if img is None:
            raise ValueError(f"Failed to read image at {resolved_path}")
        return img

    def load_images(self) -> None:
        """Load images from the database."""
        if self._is_loaded:
            self.logger.info("Images already loaded")
            return
        for idx in tqdm(range(len(self)), desc="Loading images", total=len(self)):
            loaded = self.read(self[idx].image_path)
            self[idx].image = loaded
            self[idx].size = (loaded.shape[0], loaded.shape[1])
        self._is_loaded = True
        self.logger.info("Images loaded successfully")

    def resize(self, image: np.ndarray) -> np.ndarray:
        """Resize image given np.ndarray. It first computes the new size based on the
        resize_size attribute and then resizes the image.

        Parameters
        ----------
        image : np.ndarray
            Image array, shape (height, width, channels)

        Returns
        -------
        np.ndarray
            Resized image array
        """
        if self.resize_size is None:
            return image
        height, width = image.shape[:2]
        new_width, new_height = compute_resized_dimensions(
            width, height, self.resize_size
        )
        resized_image = cv2.resize(
            image, (new_width, new_height), interpolation=cv2.INTER_AREA
        )
        return resized_image

    def resize_image(self, image_name: str) -> None:
        """Resize image item in the database.

        Parameters
        ----------
        image_name : str
            Name of the image to resize
        """
        img_item = self[image_name]
        if img_item.image is None:
            self.logger.info(f"Image {image_name} not loaded. Loading image")
            img_item.image = self.read(img_item.image_path)

        resized = self.resize(img_item.image)
        img_item.image = resized
        img_item.size = (resized.shape[0], resized.shape[1])

    def resize_db_images(self) -> None:
        """Resize all images in the database."""
        self.logger.info("Resizing images in the database")
        for image_name in tqdm(self.image_names):
            self.resize_image(image_name)

    def extract_features(
        self, image: np.ndarray, algorithm: CombinedKeyPointAlgorithm
    ) -> ImageKeyPoints:
        """Extract features from an image using the given algorithm.

        Parameters
        ----------
        image : np.ndarray
            Image array to extract features from
        algorithm : CombinedKeyPointAlgorithm
            Key point detection and description algorithm
        """
        return algorithm.detect_and_describe_keypoints(image)

    def extract_features_from_image(
        self, image_name: str, algorithm: CombinedKeyPointAlgorithm
    ) -> None:
        """Extract features from an image in the database using the given algorithm.

        Parameters
        ----------
        image_name : str
            Name of the image to extract features from
        algorithm : CombinedKeyPointAlgorithm
            Key point detection and description algorithm
        """
        img = self[image_name].image
        if img is None:
            raise ValueError(f"Image {image_name} is not loaded.")
        kp: ImageKeyPoints = self.extract_features(img, algorithm)
        self[image_name].key_points = kp

    def describe_db_images(self, algorithm: CombinedKeyPointAlgorithm) -> None:
        """Describe all images in the database using the given algorithm.

        Parameters
        ----------
        algorithm : CombinedKeyPointAlgorithm
            Key point detection and description algorithm
        """
        if not self._is_loaded:
            raise ValueError("Images are not loaded, call load_images() first")
        self.logger.info(
            f"Describing images in the database using {algorithm.__class__.__name__}"
        )
        for img_info in tqdm(self._image_db):
            self.extract_features_from_image(img_info.name, algorithm)

        self._is_described = True


class BasePipeline:
    """Base class for the localization pipeline.

    Parameters
    ----------
    map_reader : BaseMapReader
        Map reader object to read and process map images
    drone_streamer : DroneImageStreamer
        Drone image streamer object to stream drone images
    detector : CombinedKeyPointAlgorithm
        Key point detection and description algorithm
    matcher : KeyPointMatcher
        Key point matcher algorithm
    config : PipelineConfig
        Pipeline configuration object
    query_processor : QueryProcessor
        Query processor object
    logger : logging.Logger
        Logger object
    """

    def __init__(
        self,
        map_reader: BaseMapReader[Any],
        drone_streamer: DroneImageStreamer,
        detector: CombinedKeyPointAlgorithm,
        matcher: KeyPointMatcher,
        config: PipelineConfig,
        query_processor: QueryProcessor,
        logger: logging.Logger,
    ) -> None:
        self.map_reader = map_reader
        self.drone_streamer = drone_streamer
        self.detector = detector
        self.matcher = matcher
        self.config = config
        self.query_processor = query_processor
        self.logger = logger

    def estimate_and_apply_geometric_transform(
        self, mkpts0: np.ndarray, mkpts1: np.ndarray, image_shape: Tuple[int, int]
    ) -> Tuple[bool, int, Optional[np.ndarray]]:
        """Estimate and apply a geometric transform between two sets of matched keypoints.

        Parameters
        ----------
        mkpts0 : np.ndarray
            Matched keypoints from the first image.
        mkpts1 : np.ndarray
            Matched keypoints from the second image.
        image_shape : Tuple[int, int]
            Shape of the image (height, width).

        Returns
        -------
        bool
            Whether the geometric transform was estimated and applied successfully.
        int
            Number of inliers.
        Optional[np.ndarray]
            Transformed corners of shape (4, 1, 2) if successful, None otherwise.
        """
        success = False
        transformed_corners: Optional[np.ndarray] = None
        num_inliers = 0

        try:
            transformation_matrix, mask = cv2.findHomography(
                mkpts0,
                mkpts1,
                self.config.homography_method,
                self.config.homography_threshold,
                maxIters=self.config.homography_max_iter,
                confidence=self.config.homography_confidence,
            )
            num_inliers = int(np.sum(mask)) if mask is not None else 0
            h, w = image_shape

            if transformation_matrix is not None:
                pts = np.array(
                    [[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]],
                    dtype=np.float32,
                ).reshape(-1, 1, 2)
                transformed_corners = cv2.perspectiveTransform(
                    pts, transformation_matrix
                )
                success = True
        except cv2.error as e:
            self.logger.error(
                f"Failed to estimate and apply the geometric transform: {e}"
            )

        return success, num_inliers, transformed_corners if success else None

    def is_valid_homography_polygon(
        self,
        transformed_corners: Optional[np.ndarray],
        satellite_image_shape: Tuple[int, int],
    ) -> bool:
        """Validate the geometric plausibility of transformed query corners.

        Checks:

        1. All transformed corner coordinates are finite.
        2. The quadrilateral is convex (rejects self-intersecting warps).
        3. Its area ratio relative to the satellite image lies in
           ``[min_area_ratio, max_area_ratio]``.
        4. Its max/min edge length ratio does not exceed ``max_edge_ratio``.
        """
        if transformed_corners is None or not np.all(np.isfinite(transformed_corners)):
            return False

        pts = transformed_corners.reshape(4, 2).astype(np.float32)

        if not cv2.isContourConvex(pts):
            return False

        sat_area = float(satellite_image_shape[0] * satellite_image_shape[1])
        if sat_area <= 0:
            return False

        poly_area = float(cv2.contourArea(pts))
        area_ratio = poly_area / sat_area
        if (
            area_ratio < self.config.min_area_ratio
            or area_ratio > self.config.max_area_ratio
        ):
            return False

        edges = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
        min_edge = float(np.min(edges))
        max_edge = float(np.max(edges))
        if min_edge < 1e-6 or (max_edge / min_edge) > self.config.max_edge_ratio:
            return False

        return True

    def compute_geo_pose(
        self, satellite_image: Any, matching_center: Tuple[float, float]
    ) -> GpsCoordinate:
        """Compute the GPS coordinates of the drone given the satellite image and the
        matching center.

        The GPS coordinates are computed by interpolating the latitude and longitude
        based on the matching center:
        latitude = top_left.lat + abs(matching_center[1]) * (bottom_right.lat - top_left.lat)
        longitude = top_left.long + abs(matching_center[0]) * (bottom_right.long - top_left.long)

        Parameters
        ----------
        satellite_image : GeoSatelliteImage
            the satellite image
        matching_center : Tuple[float, float]
            the normalized center of the projective transform

        Returns
        -------
        GpsCoordinate
            the GPS coordinates of the drone
        """
        latitude = satellite_image.top_left.lat + abs(matching_center[1]) * (
            satellite_image.bottom_right.lat - satellite_image.top_left.lat
        )
        longitude = satellite_image.top_left.long + abs(matching_center[0]) * (
            satellite_image.bottom_right.long - satellite_image.top_left.long
        )

        return GpsCoordinate(lat=latitude, long=longitude)

    def save_viz(self, image: np.ndarray, output_path: Union[str, Path]) -> None:
        """Save the image to the output path.

        Parameters
        ----------
        image : np.ndarray
            the image to save
        output_path : Union[str, Path]
            the output path
        """
        out_path = Path(output_path) if isinstance(output_path, str) else output_path
        if not out_path.parent.exists():
            self.logger.warning(
                f"Output directory {out_path.parent} does not exist. Creating it."
            )
            out_path.parent.mkdir(parents=True)
        cv2.imwrite(str(out_path), image)

    def run_on_image(
        self, drone_image: DroneImage, output_path: Optional[Union[str, Path]] = None
    ) -> Dict[str, Any]:
        raise NotImplementedError("run_on_image method must be implemented in subclass")

    def run(
        self, output_path: Optional[Union[str, Path]] = None
    ) -> List[Dict[str, Any]]:
        raise NotImplementedError("run method must be implemented in subclass")

    def compute_metrics(self, preds: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute the metrics for the predictions.

        Parameters
        ----------
        preds : List[Dict[str, Any]]
            the predictions from the pipeline run

        Returns
        -------
        Dict[str, Any]
            the metrics for the predictions with the following keys:
            - num_matches: number of matches
            - mae: mean absolute error of the distances
            - max_distance: maximum distance of the matches
            - min_distance: minimum distance of the matches
            - ratio_matches: ratio of matches to total predictions
        """
        num_matches = 0
        total_distance = 0.0
        for pred in preds:
            num_matches += int(bool(pred["is_match"]))
            total_distance += float(pred["distance"]) if pred["is_match"] else 0.0
        return {
            "num_matches": num_matches,
            "mae": total_distance / num_matches if num_matches > 0 else 0,
            "max_distance": (
                max([pred["distance"] for pred in preds if pred["is_match"]])
                if num_matches > 0
                else 0
            ),
            "min_distance": (
                min([pred["distance"] for pred in preds if pred["is_match"]])
                if num_matches > 0
                else 0
            ),
            "ratio_matches": num_matches / len(preds) if preds else 0.0,
        }

    def draw_transform_polygon_on_image(
        self, image: np.ndarray, transformed_corners: np.ndarray
    ) -> np.ndarray:
        """Draw a polygon representing the affine transform on the image.

        Parameters
        ----------
        image : np.ndarray
            An ndarray representing the image.
        transformed_corners : np.ndarray
            A 4x1x2 array representing the transformed polygon corners.

        Returns
        -------
        np.ndarray
            The image with the transform polygon drawn.

        Notes
        -----
        The transformed_corners should contain 4 points (corners) after transformation.
        """
        corners_int = transformed_corners.astype(np.int32)
        image_with_polygon = cv2.polylines(
            image,
            [corners_int],
            isClosed=True,
            color=(255, 255, 255),
            thickness=3,
            lineType=cv2.LINE_AA,
        )
        return image_with_polygon

    def compute_center(self, transformed_corners: np.ndarray) -> Tuple[int, int]:
        """Compute the projected optical center of the homography transform.

        In projective geometry, the intersection of the two diagonals of the
        transformed rectangle (``corners[0]--corners[2]`` and
        ``corners[1]--corners[3]``) is projectively invariant and equals
        ``H((w - 1) / 2, (h - 1) / 2)`` exactly, avoiding perspective bias
        introduced by taking the area centroid of the 4 corners.

        Parameters
        ----------
        transformed_corners : np.ndarray
            A 4x1x2 array representing the transformed polygon corners in cyclic order.

        Returns
        -------
        Tuple[int, int]
            The center coordinates (cx, cy) of the transform.
        """
        pts = transformed_corners.reshape(4, 2).astype(np.float64)
        p0, p1, p2, p3 = pts[0], pts[1], pts[2], pts[3]
        d1 = p2 - p0
        d2 = p3 - p1
        denom = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(denom) < 1e-6:
            raise ValueError(
                "Degenerate transformed polygon with zero area (parallel diagonals)"
            )
        diff = p1 - p0
        t = (diff[0] * d2[1] - diff[1] * d2[0]) / denom
        center = p0 + t * d1
        return int(round(center[0])), int(round(center[1]))

    def normalize_center(
        self, center: Tuple[int, int], image_shape: Tuple[int, ...]
    ) -> Tuple[float, float]:
        """Normalize the center of the transformed polygon.

        Parameters
        ----------
        center : Tuple[int, int]
            the center of the transformed polygon
        image_shape : Tuple[int, ...]
            the shape of the image

        Returns
        -------
        Tuple[float, float]
            the normalized center coordinates (cx, cy) of the transformed polygon
        """
        cx, cy = center
        return cx / image_shape[1], cy / image_shape[0]

    def draw_center(self, image: np.ndarray, center: Tuple[int, int]) -> np.ndarray:
        """Draw the center of the affine transform on the image.

        Parameters
        ----------
        image : np.ndarray
            an ndarray representing the image
        center : Tuple[int, int]
            the center of the affine transform

        Returns
        -------
        np.ndarray
            the image with the center of the affine transform drawn
        """
        cx, cy = center
        cv2.circle(
            image,
            (cx, cy),
            radius=10,
            color=(255, 0, 255),
            thickness=5,
        )
        return image
