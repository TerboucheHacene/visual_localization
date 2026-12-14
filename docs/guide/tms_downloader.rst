TMS Satellite Downloader
========================

The :mod:`svl.tms` package lets you download geo-referenced satellite imagery from any
**Tile Map Service (TMS)** server using the
`Web Mercator projection <https://en.wikipedia.org/wiki/Web_Mercator_projection>`_ (EPSG:3857).

Core Concepts
-------------

* :class:`~svl.tms.data_structures.Tile` — represents a single ``(x, y, zoom_level)`` tile,
  automatically computing its top-left GPS corner (``lat``, ``long``),
  ``bottom_right_corner``, and ground spatial resolution in meters/pixel.
* :class:`~svl.tms.data_structures.FlightZone` — defines a rectangular geographic bounding box
  from ``(top_left_lat, top_left_long)`` to ``(bottom_right_lat, bottom_right_long)``,
  validates coordinates, and enumerates all intersecting tiles at any zoom level.
* :class:`~svl.tms.download.TileDownloader` — fetches individual tiles from a URL template
  containing ``{x}``, ``{y}``, ``{z}``, and optionally ``{api_key}``.
* :class:`~svl.tms.download.FlightZoneDownloader` — downloads all tiles for a
  :class:`~svl.tms.data_structures.FlightZone` and optionally stitches them into a PNG, JPEG,
  or GeoTIFF mosaic.

Downloading a Single Tile
-------------------------

.. code-block:: python

   from svl.tms import Tile, TileDownloader

   tms_url = "https://c.tile.openstreetmap.org/{z}/{x}/{y}.png"
   tile_downloader = TileDownloader(
       url=tms_url,
       channels=3,
       api_key=None,
       headers={"User-Agent": "svl-docs-example"},
       img_format="png",
   )

   tile = Tile(x=36856, y=18881, zoom_level=16)
   # Or construct directly from GPS coordinates:
   # tile = Tile.from_lat_long(lat=60.408615, long=22.460445, zoom_level=16)

   # Save to disk as 36856_18881_16.png
   tile_downloader.download_tile(tile, output_path="data/tiles")

   # Or fetch directly into memory as a NumPy array
   image = tile_downloader.download_tile_as_image(tile)

Downloading a Flight Zone as a Mosaic
-------------------------------------

.. code-block:: python

   from svl.tms import FlightZone, FlightZoneDownloader, TileDownloader

   flight_zone = FlightZone(
       top_left_lat=60.408615,
       top_left_long=22.460445,
       bottom_right_lat=60.400855,
       bottom_right_long=22.471289,
   )

   tile_downloader = TileDownloader(
       url="https://mt.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
       channels=3,
       img_format="png",
   )

   zone_downloader = FlightZoneDownloader(
       tile_downloader=tile_downloader,
       flight_zone=flight_zone,
   )

   zone_downloader.download_tiles_and_save_as_mosaic(
       zoom_level=16,
       output_path="data/my_flight_zone",
       mosaic_format="tiff",  # "png", "jpg", "jpeg", "tif", or "tiff"
   )

Output Directory Layout
-----------------------

``download_tiles_and_save_as_mosaic`` produces:

.. code-block:: text

   data/my_flight_zone/
   ├── mosaic.tiff
   └── tiles/
       ├── 36856_18881_16.png
       ├── 36856_18882_16.png
       ├── ...
       └── 36858_18884_16.png

Common TMS URL Templates
------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Provider
     - URL Template
   * - OpenStreetMap
     - ``https://c.tile.openstreetmap.org/{z}/{x}/{y}.png``
   * - Google Satellite
     - ``https://mt.google.com/vt/lyrs=s&x={x}&y={y}&z={z}``
   * - Esri World Imagery
     - ``https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}``

.. note::

   Always check and respect the terms of service, attribution requirements, and rate limits of
   your chosen tile provider.
