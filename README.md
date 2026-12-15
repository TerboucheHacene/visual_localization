# Visual Localization for UAVs using Satellite Imagery

This repo implements the algorithms described in the paper [Vision-based GNSS-Free Localization for UAVs in the Wild](https://arxiv.org/abs/2210.09727). The original implementation of the paper can be found [here](https://github.com/TIERS/wildnav).

This repo extends the original implementation by adding new features and improvements. The main features of the repo are:
* **TMS Downloader**: Download satellite imagery from TMS servers.
* **Visual Localization**: Given a query image, the system will localize the UAV in the satellite geo-referenced database.
* **Key Point Detection, Description and Matching**: PyTorch wrappers around Kornia local feature extractors (`ALIKED`, `DISK`, `XFeat`, `DeDoDe`) and `LightGlue` for keypoint detection, description, and matching.
* **Drone Image Dataset**: a dataset of drone images with metadata that can be used to assess the accuracy of the localization algorithm.
* **Satellite Geo-Referenced Database**: a geo-referenced database that contains the satellite images.
* **Query Processor**: a class that processes the query images (e.g., align the query images with the satellite images).


## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Satellite Geo-Referenced Database](#satellite-geo-referenced-database)
- [Drone Image Dataset](#drone-image-dataset)
- [Visual Localization](#visual-localization)
- [Benchmark Results](#benchmark-results)
- [TMS Downloader](#tms-downloader)
- [Acknowledgments](#acknowledgments)
- [References](#references)
- [License](#license)

## Overview

The following figure shows the architecture of the visual localization system. The system is composed of three main components: Key Point Detection and Description, Key Point Matching and Localization. The Key Point Detection and Description component detects and describes key points in both the query image and the satellite images. The Key Point Matching component matches the key points between the query image and the satellite images. The Localization component estimates the pose of the UAV in the satellite geo-referenced database.

![Architecture](assets/project_overview.png)

Here are some examples of localization algorithm:

![sample 01](assets/sample_01.jpg)

In this example, the query image has a sparse set of key points that are matched with the satellite image.
 ![sample 02](assets/sample_02.jpg)


## Installation

First clone the repo:

```bash
git clone git@github.com:TerboucheHacene/visual_localization.git
cd visual_localization
```

To install the dependencies, install [uv](https://docs.astral.sh/uv/) if you don't already have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then sync the environment (Python 3.10–3.12, PyTorch 2.x, plus test and lint tools):

```bash
uv sync
```

To install only the core runtime dependencies:

```bash
uv sync --no-default-groups
```

To run the localization pipeline on the bundled sample dataset (auto-detects CUDA / CPU):

```bash
uv run svl-localize
# or equivalently:
uv run python scripts/main.py
```

Run `uv run svl-localize --help` or `uv run svl-download-tiles --help` to inspect all CLI options.

## Satellite Geo-Referenced Database

Because the flight zone is generally large, it is not practical to store the satellite images in a single file. Instead, the map is split into different sections, each one is defined by the two geographical coordinates, a (latitude, longitude) pair for the top left corner and one for the bottom right corner. Each section is stored as a separate file. All the metadata of the sections are stored in a CSV file. The CSV file contains the following columns, which are stored in the **SatelliteMapReader.COLUMN_NAMES** list (in the **svl.localization.map_reader** module):

```
"Filename",
"Top_left_lat",
"Top_left_lon",
"Bottom_right_lat",
"Bottom_right_long",
```

The geo-referenced database which has been used in the paper is stored in the **data/map** directory. The flight zone is defined by the following coordinates:

```
top_left_lat = 60.408615
top_left_long = 22.460445
bottom_right_lat = 60.400855
bottom_right_long = 22.471289
```

Here is visualizations of the whole map:
![map](assets/map_tiles_arcgis_18.png)

If you want to create your own geo-referenced database, you can use the **svl.tms.FlightZoneDownloader** class to download the satellite images from a TMS server and save them.
For more information, you can check the **TMS Downloader** section.

## Drone Image Dataset

Two samples from the dataset used in the paper are stored in the **data/query** directory. The directory
contains also a metadata file that contains the following columns:

```
Filename
Latitude
Longitude
Altitude
Gimball_Roll
Gimball_Yaw
Gimball_Pitch
Flight_Roll
Flight_Yaw
Flight_Pitch
```

The goegraphical coordinates of the query images can be used to assess the accuracy of the localization algorithm.
The rotation angles of the gimball and the flight can be used to align the query images with the satellite images.

The full dataset can be found [here](https://utufi.sharepoint.com/sites/msteams_0ed7e9/Shared%20Documents/Forms/AllItems.aspx?id=%2Fsites%2Fmsteams%5F0ed7e9%2FShared%20Documents%2FDatasets%2FWIldnav%5FUAV%5FPhotographs&p=true&ga=1). The dataset contains two folders **matrice_300_session_1** and **matrice_300_session_2** containing 124 and 78 images respectively. Each subfolder contains the images and the metadata file.

## Visual Localization

Before you run your code, you need to have:

1. A satellite geo-referenced database that contains the satellite images, stored in the **data/map** directory. Feel free to use the provided database or create your own database.
2. A query image dataset that contains the query images, stored in the **data/query** directory. Feel free to use the provided dataset or create your own dataset.
3. Make sure that the metadata file of the satellite images and the query images are stored in the **data/map** and **data/query** directories respectively.

To localize the UAV in the satellite geo-referenced database, you can use the **svl.localization.pipeline.Pipeline** class to run the full pipeline.

```python
import logging
from svl.keypoint_pipeline.detection_and_description import ALIKEDAlgorithm
from svl.keypoint_pipeline.matcher import LightGlueMatcher
from svl.keypoint_pipeline.typing import ALIKEDConfig, LightGlueConfig
from svl.localization.base import PipelineConfig
from svl.localization.drone_streamer import DroneImageStreamer
from svl.localization.map_reader import SatelliteMapReader
from svl.localization.pipeline import Pipeline
from svl.localization.preprocessing import QueryProcessor

# create the map reader
map_reader = SatelliteMapReader(...)

# create the drone streamer
streamer = DroneImageStreamer(...)

# create the detector (Kornia ALIKED, DISK, XFeat, or DeDoDe)
detector = ALIKEDAlgorithm(ALIKEDConfig(device="cuda"))

# create the matcher (Kornia LightGlue)
matcher = LightGlueMatcher(LightGlueConfig(device="cuda", features="aliked"))

# create the query processor
query_processor = QueryProcessor(...)

# create the config
config = PipelineConfig(...)

# create the logger
logger = logging.getLogger("svl.Pipeline")

# create the pipeline
pipeline = Pipeline(
    map_reader=map_reader,
    drone_streamer=streamer,
    detector=detector,
    matcher=matcher,
    query_processor=query_processor,
    config=config,
    logger=logger,
)

# run the pipeline
preds = pipeline.run(output_path="path/to/output/directory")
metrics = pipeline.compute_metrics(preds)
```

For a complete example, you can check the **scripts/main.py** script. The script runs the full pipeline on the provided geo-referenced database and query images and saves the results in the **data/output** directory.

## Benchmark Results

Evaluated on the full **WildNav** UAV dataset (`matrice_300_session_1`: 124 images, `matrice_300_session_2`: 78 images; **202 images** total, ~120 m altitude) using Kornia **ALIKED (`aliked-n16rot`) + LightGlue** (`filter_threshold=0.5`, adaptive early exit) with GSD-matched query scaling, gimbal-yaw alignment (`0°` offset), and RANSAC homography verification on an NVIDIA RTX 3090, alongside the official [TIERS/wildnav](https://github.com/TIERS/wildnav) reference results:

| Method / Map Configuration | Dataset 1 (`124` imgs) | Dataset 2 (`78` imgs) | Combined (`202` imgs) | `≤ 10 m` | `≤ 20 m` | Avg Latency |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| [TIERS/wildnav](https://github.com/TIERS/wildnav) (reference, `< 50 m` criterion) | 77 (`62.1%`) \| MAE `15.82 m` | 44 (`56.4%`) \| MAE `26.58 m` | 121 (`59.9%`) \| MAE `19.73 m` | — | — | — |
| **SVL** — non-overlapping tiles (`data/map/`, 15 tiles) | 70 (`56.5%`) \| MAE **`7.27 m`** (Med `6.58 m`) | 40 (`51.3%`) \| MAE **`13.10 m`**\* (Med `8.06 m`) | 110 (`54.5%`) \| MAE **`9.39 m`**\* (Med `6.79 m`) | 78 (`38.6%`) | 102 (`50.5%`) | **`0.24 s/img`** |
| **SVL** — overlapping `3×3` TMS cells (`GeoDataProcessor`, `stride=2`, 35 cells) | **84 (`67.7%`)** \| MAE **`7.23 m`** (Med `6.52 m`) | **59 (`75.6%`)** \| MAE **`10.28 m`**\* (Med `7.88 m`) | **143 (`70.8%`)** \| MAE **`8.49 m`**\* (Med `6.83 m`) | **106 (`52.5%`)** | **140 (`69.3%`)** | **`0.40 s/img`** |

\*Under the reference `< 50 m` criterion, overlapping `3×3` cells localize **142/202 (`70.3%`)** at **MAE `8.07 m`** (Dataset 2: **58/78 (`74.4%`)**, MAE **`9.30 m`**), and non-overlapping `data/map/` tiles localize **108/202 (`53.5%`)** at **MAE `8.61 m`**. The remaining 1–2 matches `> 50 m` are genuine ground-patch matches (`14–83` inliers) during the oblique-pitch (`-51°` to `-66°` gimbal tilt) segment of `matrice_300_session_2`, where the camera optical center projects 50–70 m ahead of the UAV's nadir GPS position (`0` false positives).


## TMS Downloader

The TMS Downloader is a tool that allows you to download satellite imagery from TMS servers. The API allows you to download satellite imagery from TMS servers and save it to disk. The API supports the following features:

* Download satellite imagery from any TMS server that uses the[ Web Mercator projection](https://en.wikipedia.org/wiki/Web_Mercator_projection)
* Save the satellite tile as PNG files
* Download a rectangular map region by specifying the GPS coordinates of the top-left and bottom-right corners of the map region and saving the map region as a set of PNG files.
* Or save the map region as a single PNG/tiff/GeoTIFF file.

To download a single tile, you should specify the x, y, and the zoom level:

```python
from svl.tms import TileDownloader
from svl.tms.data_structures import Tile

tms_url = "https://c.tile.openstreetmap.org/{z}/{x}/{y}.png"
tile_downloader = TileDownloader(
    url=tms_url,
    channels=3,
    api_key=None,
    headers=None,
    img_format="png",
)

tile = Tile(x=36856, y=18881, zoom_level=16)
output_path = "path/to/output/directory"
tile_downloader.download_tile(tile, output_path)

# or you can get the image as a numpy array
image = tile_downloader.download_tile_as_image(tile)

```

To download a map region, you should define a **FlightZone** object by specifying the GPS coordinates of the top-left and bottom-right corners of the map region:

```python
from svl.tms import FlightZoneDownloader, FlightZone, TileDownloader

# define the flight zone
flight_zone = FlightZone(
    top_left_lat=60.408615,
    top_left_long=22.460445,
    bottom_right_lat=60.400855,
    bottom_right_long=22.471289,
)

# define the tile downloader
tms_url = "https://mt.google.com/vt/lyrs=s&x={x}&y={y}&z={z}"
tile_downloader = TileDownloader(
    url=tms_url,
    channels=3,
    api_key=None,
    headers=None,
    img_format="png",
)

# define the flight zone downloader
flight_zone_downloader = FlightZoneDownloader(
    tile_downloader=tile_downloader,
    flight_zone=flight_zone,
)

# download the tiles and save them as a mosaic
output_path = "path/to/output/directory"
flight_zone_downloader.download_tiles_and_save_as_mosaic(
    zoom_level=16,
    output_path=output_path,
    mosaic_format="tiff",
)
```

The structure of the output directory will be as follows:

```
output_path
├── mosaic.tiff
└── tiles
    ├── 36856_18881_16.png
    ├── 36856_18882_16.png
    ├── 36856_18883_16.png
    ├── 36856_18884_16.png
    ├── 36857_18881_16.png
    ├── 36857_18882_16.png
    ├── 36857_18883_16.png
    ├── 36857_18884_16.png
    ├── 36858_18881_16.png
    ├── 36858_18882_16.png
    ├── 36858_18883_16.png
    └── 36858_18884_16.png
```


# TODO

* Add oblique-pitch ground-to-UAV back-projection in `BasePipeline`
* Add local-neighborhood spatial search and temporal trajectory filtering for real-time sequential localization
* Add detector-free dense matchers (e.g., `LoFTR` / `RoMa`) for low-texture terrain
* Support ONNX Runtime inference (`kornia.feature.OnnxLightGlue`) for lightweight deployment
* Add Notebook examples
* Any other suggestions are welcome


# Acknowledgments

The original implementation of the paper can be found [here](https://github.com/TIERS/wildnav). I would like to thank the authors of the paper for making their code available.

I would also like to thank the [Kornia](https://github.com/kornia/kornia) maintainers and the authors of ALIKED, DISK, XFeat, DeDoDe, and LightGlue for making their open-source implementations and pretrained weights available.

Finally, I hope this project will be useful for other researchers and developers who are working on visual localization for UAVs using satellite imagery.

# References

* [Vision-based GNSS-Free Localization for UAVs in the Wild](https://arxiv.org/abs/2210.09727)
* [ALIKED: A Lighter Keypoint and Descriptor Extraction Network via Deformable Transformation](https://arxiv.org/abs/2304.03608)
* [LightGlue: Local Feature Matching at Light Speed](https://arxiv.org/abs/2306.13643)
* [Kornia: an Open Source Differentiable Computer Vision Library for PyTorch](https://arxiv.org/abs/1910.02190)


# License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
