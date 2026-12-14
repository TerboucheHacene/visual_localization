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
