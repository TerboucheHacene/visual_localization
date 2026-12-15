Visual Localization Pipeline
============================

This guide explains how SVL localizes drone imagery against a satellite database and how to
configure each stage of the pipeline.

Localization Workflow
---------------------

For each drone query image yielded by
:class:`~svl.localization.drone_streamer.DroneImageStreamer`,
:class:`~svl.localization.pipeline.Pipeline` performs the following steps:

1. **Query preprocessing**: :class:`~svl.localization.preprocessing.QueryProcessor` resizes
   and/or warps the drone image.
2. **Feature extraction**: :class:`~svl.keypoint_pipeline.base.CombinedKeyPointAlgorithm`
   (e.g. :class:`~svl.keypoint_pipeline.detection_and_description.ALIKEDAlgorithm`,
   :class:`~svl.keypoint_pipeline.detection_and_description.DISKAlgorithm`,
   :class:`~svl.keypoint_pipeline.detection_and_description.XFeatAlgorithm`, or
   :class:`~svl.keypoint_pipeline.detection_and_description.DeDoDeAlgorithm`) detects
   keypoints and computes descriptors on the query image (database satellite images are
   pre-described once via ``map_reader.describe_db_images(detector)``). When warping produces
   black rotation borders, keypoints outside the eroded ``DroneImage.valid_mask`` are filtered out.
3. **Keypoint matching**: :class:`~svl.keypoint_pipeline.base.KeyPointMatcher` (e.g.
   :class:`~svl.keypoint_pipeline.matcher.LightGlueMatcher`) matches query keypoints against
   every satellite image in the map reader.
4. **Geometric verification & ranking**: For candidate images with enough matches,
   ``cv2.findHomography`` estimates a projective transform (configured via
   :class:`~svl.localization.base.PipelineConfig`) and projects the four corners of the drone
   image onto the satellite image. Candidates are verified for a minimum RANSAC inlier count
   (``min_inliers``) and valid projected footprint geometry (finite corners, convexity, area ratio,
   and edge ratio), then ranked by ``(num_inliers, mean_match_confidence)``.
5. **Geo-pose estimation**: The projective center of the query image is computed as the
   intersection of the projected quad diagonals (equivalent to projecting the exact image center
   through the homography), normalized to ``[0, 1]``, and interpolated between the satellite
   section's top-left and bottom-right GPS corners.
6. **Evaluation & visualization**: When ground truth is present, Haversine error is computed
   via :func:`~svl.tms.geo.haversine_distance`, and an optional match plot is saved to disk.

Map Readers & Pipelines
-----------------------

SVL provides multiple map readers depending on how your satellite imagery is stored:

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Map Reader
     - Paired Pipeline
     - Use Case
   * - :class:`~svl.localization.map_reader.SatelliteMapReader`
     - :class:`~svl.localization.pipeline.Pipeline`
     - Directory of map sections with a CSV metadata file (e.g. ``data/map/``).
   * - :class:`~svl.localization.map_reader.TileSatelliteMapReader`
     - :class:`~svl.localization.tile_pipeline.TilePipeline`
     - Directory of Web Mercator TMS tiles named ``x_y_z.png``.
   * - :class:`~svl.localization.map_reader.MosaicSatelliteMapReader`
     - Custom / single-image
     - Stitches TMS tiles into a single :class:`~svl.tms.data_structures.Mosaic` object.

Query Preprocessing
-------------------

:class:`~svl.localization.preprocessing.QueryProcessor` accepts an ordered list of
``processings`` (``"resize"``, ``"warp"``):

* **Fixed-size resizing**: Provide ``size=(800,)`` (longest edge) or ``size=(width, height)``
  to resize images using :func:`~svl.utils.image.compute_resized_dimensions`.
* **Resolution-matched resizing (GSD)**: Omit ``size`` and pass both a
  :class:`~svl.tms.data_structures.CameraModel` and ``satellite_resolution`` (meters/pixel,
  e.g. from :func:`~svl.tms.geo.resolution_at_zoom_level`). The drone image is scaled based on
  its altitude and horizontal FOV so its ground sample distance matches the satellite map.
* **Orientation alignment (``"warp"``)**: Rotates the query image clockwise to align its heading
  with north-up satellite imagery (controlled via ``yaw_source="gimbal"`` or ``"flight"`` and
  optional ``yaw_offset_deg``) and attaches an eroded ``DroneImage.valid_mask`` so synthetic
  rotation-border corners are excluded from matching.

.. code-block:: python

   from svl.localization.preprocessing import QueryProcessor
   from svl.tms.data_structures import CameraModel

   camera = CameraModel(
       focal_length=4.5 / 1000,
       resolution_width=4056,
       resolution_height=3040,
       hfov_deg=73.7,
   )

   processor = QueryProcessor(
       processings=["resize", "warp"],
       camera_model=camera,
       satellite_resolution=0.2486,
       yaw_source="gimbal",
       yaw_offset_deg=0.0,
   )

Tuning Homography & Matching
----------------------------

Use :class:`~svl.localization.base.PipelineConfig`,
:class:`~svl.keypoint_pipeline.typing.ALIKEDConfig`, and
:class:`~svl.keypoint_pipeline.typing.LightGlueConfig` to balance recall, precision, and speed:

.. code-block:: python

   import cv2
   from svl.localization.base import PipelineConfig

   config = PipelineConfig(
       homography_method=cv2.RANSAC,
       homography_threshold=5.0,
       homography_confidence=0.995,
       homography_max_iter=2000,
       min_inliers=8,
       check_homography_geometry=True,
       min_area_ratio=0.02,
       max_area_ratio=2.0,
       max_edge_ratio=5.0,
   )

.. tip::

   When building a map database from Web Mercator TMS tiles, assembling overlapping cells with
   :class:`~svl.localization.data.GeoDataProcessor` (e.g. ``grid_size=3, stride=2`` at zoom 18)
   eliminates tile-boundary misses compared to non-overlapping map cuts.
