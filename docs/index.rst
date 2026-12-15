SVL — Satellite Visual Localization
===================================

**SVL** (*Satellite Visual Localization*) is a Python library for **GNSS-free UAV localization**
using geo-referenced satellite imagery. It implements and extends the algorithms described in
`Vision-based GNSS-Free Localization for UAVs in the Wild <https://arxiv.org/abs/2210.09727>`_
(*WildNav*), providing modular abstractions for keypoint detection, feature matching,
query preprocessing, and Tile Map Service (TMS) satellite map downloading.

.. figure:: ../assets/project_overview.png
   :alt: SVL Visual Localization Architecture
   :align: center
   :width: 95%

   Overview of the SVL pipeline: keypoints extracted from real-time drone imagery are matched
   against a geo-referenced satellite database to estimate the UAV's GPS position.

Key Features
------------

.. container:: svl-feature-grid

   .. container:: svl-feature-card

      **Visual Localization Pipelines**

      End-to-end localization via :class:`~svl.localization.pipeline.Pipeline` (CSV-referenced
      map sections) and :class:`~svl.localization.tile_pipeline.TilePipeline` (TMS tile grids),
      complete with RANSAC homography estimation, GPS interpolation, visualization, and Haversine
      error metrics.

   .. container:: svl-feature-card

      **Keypoint Detection & Matching**

      Clean abstract interfaces (:class:`~svl.keypoint_pipeline.base.CombinedKeyPointAlgorithm`
      and :class:`~svl.keypoint_pipeline.base.KeyPointMatcher`) with built-in PyTorch wrappers
      for **SuperPoint** and **SuperGlue**.

   .. container:: svl-feature-card

      **TMS Satellite Downloader**

      Download Web Mercator tiles from any TMS provider (OSM, Google Satellite, ArcGIS, etc.)
      using :class:`~svl.tms.download.TileDownloader` and
      :class:`~svl.tms.download.FlightZoneDownloader`, and export mosaics as PNG, JPEG, or
      GeoTIFF.

   .. container:: svl-feature-card

      **Query Preprocessing**

      Align and scale incoming drone query images to satellite imagery using
      :class:`~svl.localization.preprocessing.QueryProcessor` with fixed-size resizing,
      GSD-based camera scaling, and orientation-based perspective warping.

Sample Results
--------------

Below are example localization outputs showing matched SuperPoint/SuperGlue keypoints, the
estimated homography footprint (white polygon), predicted center, and ground-truth vs.
predicted GPS coordinates.

.. figure:: ../assets/sample_01.jpg
   :alt: Localization sample 01
   :align: center
   :width: 90%

   Dense keypoint match between a drone query image and its corresponding satellite map section.

.. figure:: ../assets/sample_02.jpg
   :alt: Localization sample 02
   :align: center
   :width: 90%

   Localization example with a sparser set of matched keypoints.

Benchmark Results (WildNav)
---------------------------

Evaluated on the full **WildNav** UAV dataset (``matrice_300_session_1``: 124 images,
``matrice_300_session_2``: 78 images; **202 images** total, ~120 m altitude) using
SuperPoint + SuperGlue (``outdoor``) on an NVIDIA RTX 3090, compared with the official
`TIERS/wildnav <https://github.com/TIERS/wildnav>`_ reference implementation:

.. list-table::
   :header-rows: 1
   :widths: 30 18 18 18 8 8

   * - Method / Map Configuration
     - Dataset 1 (124)
     - Dataset 2 (78)
     - Combined (202)
     - ``≤ 10 m``
     - ``≤ 20 m``
   * - `TIERS/wildnav <https://github.com/TIERS/wildnav>`_ (reference, ``< 50 m``)
     - 77 (62.1%) | MAE 15.82 m
     - 44 (56.4%) | MAE 26.58 m
     - 121 (59.9%) | MAE 19.73 m
     - —
     - —
   * - **SVL** — ``data/map/`` (15 tiles, 0.53 s/img)
     - 69 (55.6%) | MAE **7.03 m**
     - 37 (47.4%) | MAE **12.31 m**
     - 106 (52.5%) | MAE **8.87 m**
     - 75 (37.1%)
     - 101 (50.0%)
   * - **SVL** — overlapping 3×3 TMS cells (35 cells, 1.11 s/img)
     - **81 (65.3%)** | MAE **6.99 m**
     - **54 (69.2%)** | MAE **15.39 m**\*
     - **135 (66.8%)** | MAE **10.35 m**\*
     - **96 (47.5%)**
     - **125 (61.9%)**

\*Under the reference ``< 50 m`` criterion, overlapping 3×3 cells localize **132/202 (65.3%)** at
**MAE 9.05 m** (Dataset 2: **51/78 (65.4%)**, MAE **12.34 m**). The 3 additional matches ``> 50 m``
are valid ground-patch matches during the oblique-pitch (``-60°`` to ``-67°``) segment of
``matrice_300_session_2`` (0 false positives).

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   installation
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   guide/datasets
   guide/localization
   guide/tms_downloader
   guide/extending

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   modules

.. toctree::
   :maxdepth: 1
   :caption: Project

   references

Indices and Tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
