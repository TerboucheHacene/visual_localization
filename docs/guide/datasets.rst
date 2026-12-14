Datasets & Metadata Formats
===========================

SVL works with two complementary datasets: a **satellite geo-referenced database** covering the
flight zone, and a **drone query image dataset** captured during flight.

Satellite Geo-Referenced Database
---------------------------------

Because flight zones are typically large, satellite imagery is partitioned into smaller sections
or Web Mercator tiles stored in a directory (e.g., ``data/map/``).

CSV-Referenced Map Sections
^^^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`~svl.localization.map_reader.SatelliteMapReader` expects a directory containing image
files (``.png``, ``.jpg``, ``.jpeg``) and a **single CSV file** with the columns defined in
``SatelliteMapReader.COLUMN_NAMES``:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Column
     - Description
   * - ``Filename``
     - Image filename (e.g. ``sat_map_00.png``). Matched by file stem.
   * - ``Top_left_lat``
     - Latitude (degrees) of the top-left corner.
   * - ``Top_left_lon``
     - Longitude (degrees) of the top-left corner.
   * - ``Bottom_right_lat``
     - Latitude (degrees) of the bottom-right corner.
   * - ``Bottom_right_long``
     - Longitude (degrees) of the bottom-right corner.

Example (``data/map/map.csv``):

.. code-block:: text

   Filename,Top_left_lat,Top_left_lon,Bottom_right_lat,Bottom_right_long
   "sat_map_00.png",60.403962,22.460441,60.402409,22.464059
   "sat_map_01.png",60.403963,22.464054,60.402409,22.467672

The bundled sample map covers the WildNav flight zone:

.. code-block:: python

   top_left_lat = 60.408615
   top_left_long = 22.460445
   bottom_right_lat = 60.400855
   bottom_right_long = 22.471289

.. figure:: ../../assets/map_tiles_arcgis_18.png
   :alt: Satellite map of the bundled flight zone
   :align: center
   :width: 85%

   Full satellite map visualization of the bundled WildNav flight zone (zoom level 18).

TMS Tile Directories
^^^^^^^^^^^^^^^^^^^^

:class:`~svl.localization.map_reader.TileSatelliteMapReader` and
:class:`~svl.localization.map_reader.MosaicSatelliteMapReader` read Web Mercator tiles directly
without a CSV file. Tile filenames must follow the convention ``{x}_{y}_{zoom_level}.png``
(for example ``36856_18881_16.png``), which matches the output of
:doc:`tms_downloader`.

Drone Query Image Dataset
-------------------------

:class:`~svl.localization.drone_streamer.DroneImageStreamer` streams drone images from a folder
(e.g., ``data/query/``).

* **Without ground truth** (``has_gt=False``): streams all image files found in the folder.
* **With ground truth** (``has_gt=True``): reads a single CSV metadata file containing the
  columns listed in ``DroneImageStreamer.COLUMN_NAMES``:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Column
     - Description
   * - ``Filename``
     - Drone image filename relative to ``image_folder``.
   * - ``Latitude`` / ``Longitude``
     - Ground-truth UAV GPS position (degrees).
   * - ``Altitude``
     - UAV altitude above ground (meters), used for GSD-based scaling.
   * - ``Gimball_Roll``, ``Gimball_Yaw``, ``Gimball_Pitch``
     - Camera gimbal orientation angles (degrees).
   * - ``Flight_Roll``, ``Flight_Yaw``, ``Flight_Pitch``
     - UAV airframe orientation angles (degrees).

Two sample images from the WildNav dataset are bundled in ``data/query/``. The full dataset
(``matrice_300_session_1`` with 124 images and ``matrice_300_session_2`` with 78 images) is
available from the original WildNav release.
