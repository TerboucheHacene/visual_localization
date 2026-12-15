API Reference
=============

This section documents the public modules, classes, and functions of the ``svl`` package.

.. list-table:: Package Overview
   :header-rows: 1
   :widths: 30 70

   * - Subpackage
     - Responsibility
   * - :doc:`svl.localization`
     - Map readers, drone image streaming, query preprocessing, localization pipelines, and cell
       dataset generation.
   * - :doc:`svl.keypoint_pipeline`
     - Abstract detector/descriptor/matcher interfaces, Kornia feature extractor & LightGlue
       wrappers, and ``ImageKeyPoints`` container.
   * - :doc:`svl.tms`
     - Web Mercator projection math, ``Tile``/``FlightZone``/``CameraModel`` data structures,
       and TMS tile/mosaic downloaders.
   * - :doc:`svl.utils`
     - Coordinate/zoom validation checks, geographic constants, custom exceptions, and
       YAML/JSON helpers.

.. toctree::
   :maxdepth: 3

   svl.localization
   svl.keypoint_pipeline
   svl.tms
   svl.utils
