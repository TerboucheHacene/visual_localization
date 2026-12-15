import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.cm as cm
import numpy as np
from tqdm import tqdm

from svl.keypoint_pipeline.base import CombinedKeyPointAlgorithm, KeyPointMatcher
from svl.keypoint_pipeline.typing import ImageKeyPoints
from svl.localization.base import BasePipeline, PipelineConfig
from svl.localization.drone_streamer import DroneImageStreamer
from svl.localization.map_reader import SatelliteMapReader
from svl.localization.preprocessing import QueryProcessor
from svl.tms.data_structures import DroneImage, GeoSatelliteImage
from svl.tms.geo import haversine_distance
from svl.tms.schemas import GpsCoordinate
from svl.utils.image import make_matching_plot


class Pipeline(BasePipeline):
    """Class to run the localization pipeline based on keypoint matching.

    The pipeline consists of the following steps:

    1. Detect keypoints in the drone image.
    2. Match the keypoints with the keypoints in the satellite image.
    3. Estimate the projective transform between the matched keypoints.
    4. Compute the center of the transformed polygon.
    5. Compute the predicted GPS coordinates based on the center.
    6. Compute the haversine distance between the predicted GPS coordinates and the
       ground truth GPS coordinates.
    7. Save the visualization of the matching results.

    Parameters
    ----------
    map_reader : SatelliteMapReader
        the map reader to read the satellite images, stored in a database
    drone_streamer : DroneImageStreamer
        the drone image streamer to read the drone images
    detector : CombinedKeyPointAlgorithm
        the keypoint detector to accomplish the detection and description of keypoints
    matcher : KeyPointMatcher
        the keypoint matcher to accomplish the matching of keypoints
    config : PipelineConfig
        the configuration of the pipeline
    query_processor : QueryProcessor
        the query processor to preprocess the query image (resize, warp, etc.)
    logger : logging.Logger
        the logger to use for logging
    """

    def __init__(
        self,
        map_reader: SatelliteMapReader,
        drone_streamer: DroneImageStreamer,
        detector: CombinedKeyPointAlgorithm,
        matcher: KeyPointMatcher,
        config: PipelineConfig,
        query_processor: QueryProcessor,
        logger: logging.Logger,
    ) -> None:
        super().__init__(
            map_reader=map_reader,
            drone_streamer=drone_streamer,
            detector=detector,
            matcher=matcher,
            config=config,
            query_processor=query_processor,
            logger=logger,
        )

    def run_on_image(
        self, drone_image: DroneImage, output_path: Optional[Union[str, Path]] = None
    ) -> Dict[str, Any]:
        """Run the pipeline on a single drone image.

        Parameters
        ----------
        drone_image : DroneImage
            the drone image to process
        output_path : Optional[Union[str, Path]]
            the output path to save the visualization

        Returns
        -------
        Dict[str, Any]
            The prediction results with the following keys:

            - ``is_match`` (bool): whether a match was found
            - ``gt_coordinate`` (Optional[GpsCoordinate]): the ground truth GPS coordinate
            - ``predicted_coordinate`` (Optional[GpsCoordinate]): the predicted GPS coordinate
            - ``center`` (Optional[Tuple[float, float]]): the normalized center of the transform
            - ``best_dst`` (Optional[np.ndarray]): the transformed corner coordinates
            - ``num_inliers`` (Optional[int]): number of RANSAC homography inliers
            - ``matched_image`` (Optional[GeoSatelliteImage]): the matched satellite image
            - ``distance`` (Optional[float]): the haversine distance in meters between the
              predicted and ground truth GPS coordinates
        """
        self.logger.info(f"Processing image {drone_image.name}")
        if drone_image.image is None:
            raise ValueError(f"Drone image {drone_image.name} is not loaded.")

        best_score: Tuple[int, float] = (-1, -1.0)
        best_dst: Optional[np.ndarray] = None
        best_denormalized_center: Optional[Tuple[int, int]] = None
        matched_image: Optional[GeoSatelliteImage] = None
        is_match = False
        predicted_coordinates: Optional[GpsCoordinate] = None
        center: Optional[Tuple[float, float]] = None
        distance: Optional[float] = None
        matched_kpts0: Optional[np.ndarray] = None
        matched_kpts1: Optional[np.ndarray] = None
        features_mean: Optional[np.ndarray] = None
        matched_confidence: Optional[np.ndarray] = None
        matched_valid: Optional[np.ndarray] = None
        matched_inliers: Optional[int] = None

        drone_kps = self.detector.detect_and_describe_keypoints(drone_image.image)
        if drone_image.valid_mask is not None and len(drone_kps.keypoints) > 0:
            kpts_arr = np.asarray(drone_kps.keypoints)
            pts_int = np.round(kpts_arr).astype(int)
            mh, mw = drone_image.valid_mask.shape[:2]
            xs = np.clip(pts_int[:, 0], 0, mw - 1)
            ys = np.clip(pts_int[:, 1], 0, mh - 1)
            keep = drone_image.valid_mask[ys, xs] > 0
            drone_kps = ImageKeyPoints(
                keypoints=drone_kps.keypoints[keep],
                descriptors=drone_kps.descriptors[keep],
                scores=(
                    drone_kps.scores[keep] if drone_kps.scores is not None else None
                ),
                image_size=drone_kps.image_size,
            )
        drone_image.key_points = drone_kps

        gt_coordinates: Optional[GpsCoordinate] = (
            GpsCoordinate(
                lat=drone_image.geo_point.latitude,
                long=drone_image.geo_point.longitude,
            )
            if drone_image.geo_point is not None
            else None
        )

        for idx in tqdm(
            range(len(self.map_reader)),
            desc="Matching images",
            total=len(self.map_reader),
        ):
            satellite_image: GeoSatelliteImage = self.map_reader[idx]
            if satellite_image.key_points is None or satellite_image.image is None:
                continue

            # Match the keypoints
            matches, confidence = self.matcher.match_keypoints(
                drone_kps, satellite_image.key_points
            )
            valid = matches > -1
            mkpts0 = np.asarray(drone_kps.keypoints)[valid]
            mkpts1 = np.asarray(satellite_image.key_points.keypoints)[matches[valid]]

            if len(mkpts0) < 4:
                self.logger.debug(
                    f"Skipping image {satellite_image.name} not enough matches {len(mkpts0)}"
                )
                continue

            ret, num_inliers, dst = self.estimate_and_apply_geometric_transform(
                mkpts0, mkpts1, (drone_image.image.shape[0], drone_image.image.shape[1])
            )

            if not ret or dst is None or num_inliers < self.config.min_inliers:
                continue

            mean_conf = float(np.mean(confidence[valid])) if np.any(valid) else 0.0
            candidate_score = (num_inliers, mean_conf)
            if candidate_score <= best_score:
                continue

            if (
                self.config.check_homography_geometry
                and not self.is_valid_homography_polygon(
                    dst,
                    (satellite_image.image.shape[0], satellite_image.image.shape[1]),
                )
            ):
                continue

            try:
                denormalized_center = self.compute_center(dst)
            except Exception as e:
                self.logger.error(f"Error computing center: {e}")
                continue

            candidate_center = self.normalize_center(
                denormalized_center, satellite_image.image.shape
            )
            if (
                candidate_center[0] < 0
                or candidate_center[0] > 1
                or candidate_center[1] < 0
                or candidate_center[1] > 1
            ):
                continue

            best_score = candidate_score
            center = candidate_center
            best_denormalized_center = denormalized_center
            best_dst = dst
            matched_image = satellite_image
            features_mean = np.mean(mkpts0, axis=0)
            matched_kpts0 = mkpts0
            matched_kpts1 = mkpts1
            matched_confidence = confidence
            matched_valid = valid
            matched_inliers = num_inliers

        if (
            best_dst is not None
            and matched_image is not None
            and center is not None
            and best_denormalized_center is not None
            and features_mean is not None
            and matched_confidence is not None
            and matched_valid is not None
        ):
            predicted_coordinates = self.compute_geo_pose(matched_image, center)

            if gt_coordinates is not None:
                distance = haversine_distance(gt_coordinates, predicted_coordinates)
            is_match = True
            color = cm.jet(matched_confidence[matched_valid])
            if (
                output_path
                and matched_image.image is not None
                and matched_image.key_points is not None
                and matched_kpts0 is not None
                and matched_kpts1 is not None
            ):
                viz_satellite_image = matched_image.image.copy()
                viz_satellite_image = self.draw_transform_polygon_on_image(
                    viz_satellite_image, best_dst
                )
                viz_satellite_image = self.draw_center(
                    viz_satellite_image, best_denormalized_center
                )
                viz_drone_image = drone_image.image.copy()
                viz_drone_image = self.draw_center(
                    viz_drone_image, (int(features_mean[0]), int(features_mean[1]))
                )
                out_dir = (
                    Path(output_path) if isinstance(output_path, str) else output_path
                )
                viz_path = out_dir / f"{drone_image.name}_viz.jpg"
                out = make_matching_plot(
                    image0=viz_drone_image,
                    image1=viz_satellite_image,
                    kpts0=drone_kps.keypoints,
                    kpts1=matched_image.key_points.keypoints,
                    mkpts0=matched_kpts0,
                    mkpts1=matched_kpts1,
                    color=color,
                    text="",
                    path=None,
                    show_keypoints=True,
                    small_text=[
                        f"GT: {gt_coordinates}",
                        f"Pred: {predicted_coordinates}",
                    ],
                )
                self.save_viz(out, viz_path)
            self.logger.info(
                f"Predicted coordinates: {predicted_coordinates}, GT coordinates: {gt_coordinates}"
            )
            if distance is not None:
                self.logger.info(f"Haversine distance in meters: {distance * 1000}")
        else:
            self.logger.warning(f"No match found for {drone_image.name}")

        return {
            "is_match": is_match,
            "gt_coordinate": gt_coordinates,
            "predicted_coordinate": predicted_coordinates,
            "center": center,
            "best_dst": best_dst,
            "num_inliers": matched_inliers,
            "matched_image": matched_image,
            "distance": distance * 1000 if distance is not None else None,
        }

    def run(
        self, output_path: Optional[Union[str, Path]] = None
    ) -> List[Dict[str, Any]]:
        """Run the pipeline on all drone images.

        Parameters
        ----------
        output_path : Optional[Union[str, Path]]
            the output path to save the visualization

        Returns
        -------
        List[Dict[str, Any]]
            the prediction results for all drone images
        """
        self.logger.info(f"Running the pipeline on {len(self.drone_streamer)} images")
        preds = []
        num_matches = 0
        for drone_image in self.drone_streamer:
            query = self.query_processor(drone_image)
            pred = self.run_on_image(query, output_path)
            pred["matched_image"] = (
                pred["matched_image"].name if pred["matched_image"] else None
            )
            preds.append(pred)
            num_matches += int(bool(pred["is_match"]))
            if (
                pred["is_match"]
                and pred["distance"] is not None
                and pred["distance"] > 50
            ):
                self.logger.warning(
                    f"Large distance: {pred['distance']} for {drone_image.name}"
                )
        self.logger.info(
            f"Number of matches: {num_matches} among {len(self.drone_streamer)} images"
        )
        return preds
