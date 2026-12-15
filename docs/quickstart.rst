Quickstart
==========

This guide walks through running the full visual localization pipeline on the sample satellite
map (``data/map/``) and drone query images (``data/query/``) included in the repository.

Running the Demo Script
-----------------------

The fastest way to see SVL in action is to run ``svl-localize`` (or ``scripts/main.py``):

.. code-block:: bash

   uv run svl-localize
   # or:
   uv run python scripts/main.py

Visualizations are written to ``data/output/<image_name>_viz.jpg``, and evaluation metrics are
printed to the console.

Step-by-Step Python Example
---------------------------

The snippet below mirrors ``scripts/main.py`` and illustrates how each component connects:

.. code-block:: python

   import logging
   from pathlib import Path
   from pprint import pprint

   import torch

   from svl.keypoint_pipeline.detection_and_description import SuperPointAlgorithm
   from svl.keypoint_pipeline.matcher import SuperGlueMatcher
   from svl.keypoint_pipeline.typing import SuperGlueConfig, SuperPointConfig
   from svl.localization.drone_streamer import DroneImageStreamer
   from svl.localization.map_reader import SatelliteMapReader
   from svl.localization.pipeline import Pipeline, PipelineConfig
   from svl.localization.preprocessing import QueryProcessor
   from svl.tms.data_structures import CameraModel

   logging.basicConfig(
       format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
       level=logging.INFO,
       datefmt="%H:%M:%S",
   )

   device = "cuda" if torch.cuda.is_available() else "cpu"

   # 1. Initialize SuperPoint detector/descriptor
   superpoint = SuperPointAlgorithm(
       SuperPointConfig(
           device=device,
           nms_radius=4,
           keypoint_threshold=0.01,
           max_keypoints=-1,
       )
   )

   # 2. Initialize SuperGlue matcher
   superglue = SuperGlueMatcher(
       SuperGlueConfig(
           device=device,
           weights="outdoor",
           sinkhorn_iterations=20,
           match_threshold=0.5,
       )
   )

   # 3. Load, resize, and pre-describe the satellite database
   map_reader = SatelliteMapReader(
       db_path=Path("data/map/"),
       resize_size=(800,),
       logger=logging.getLogger("svl.SatelliteMapReader"),
   )
   map_reader.initialize_db()
   map_reader.setup_db()
   map_reader.resize_db_images()
   map_reader.describe_db_images(superpoint)

   # 4. Stream drone query images (with ground-truth CSV metadata)
   streamer = DroneImageStreamer(
       image_folder="data/query/",
       has_gt=True,
       logger=logging.getLogger("svl.DroneImageStreamer"),
   )

   # 5. Configure query preprocessing
   camera_model = CameraModel(
       focal_length=4.5 / 1000,  # 4.5 mm
       resolution_width=4056,
       resolution_height=3040,
       hfov_deg=73.7,
   )
   query_processor = QueryProcessor(
       processings=["resize", "warp"],
       camera_model=camera_model,
       satellite_resolution=0.2486,
   )

   # 6. Run the localization pipeline
   pipeline = Pipeline(
       map_reader=map_reader,
       drone_streamer=streamer,
       detector=superpoint,
       matcher=superglue,
       query_processor=query_processor,
       config=PipelineConfig(),
       logger=logging.getLogger("svl.Pipeline"),
   )

   output_path = Path("data/output")
   output_path.mkdir(parents=True, exist_ok=True)

   preds = pipeline.run(output_path=output_path)
   metrics = pipeline.compute_metrics(preds)
   pprint(metrics)

Understanding the Output
------------------------

``pipeline.run(...)`` returns a list of prediction dictionaries (one per drone query image)
containing:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Description
   * - ``is_match``
     - ``True`` if a valid homography and in-bounds center were found.
   * - ``gt_coordinate``
     - Ground-truth :class:`~svl.tms.schemas.GpsCoordinate` from metadata.
   * - ``predicted_coordinate``
     - Estimated :class:`~svl.tms.schemas.GpsCoordinate` interpolated on the matched map section.
   * - ``center``
     - Normalized ``(cx, cy)`` centroid coordinates in ``[0, 1]`` on the matched satellite image.
   * - ``best_dst``
     - ``(4, 1, 2)`` array of the drone image corners projected onto the satellite image.
   * - ``num_inliers``
     - Number of RANSAC homography inliers.
   * - ``matched_image``
     - Stem name of the matched satellite map image (or ``None``).
   * - ``distance``
     - Haversine localization error in **meters** (or ``None`` if unmatched).

``pipeline.compute_metrics(preds)`` aggregates these into ``num_matches``, ``ratio_matches``,
``mae`` (meters), ``min_distance``, and ``max_distance``.
