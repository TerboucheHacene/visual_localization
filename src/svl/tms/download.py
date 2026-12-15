import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import rasterio
import requests
from rasterio.transform import Affine
from tqdm import tqdm

from svl.tms.data_structures import FlightZone, Tile

PathLike = Union[str, Path]


class TileDownloader:
    """Class for downloading tiles from a TMS server.

    Parameters
    ----------
    url : str
        URL for downloading the tiles. The URL should contain the following placeholders:
        - {x}: x coordinate of the tile
        - {y}: y coordinate of the tile
        - {z}: zoom level of the tile
        - {api_key}: API key for accessing the server
    channels : int
        number of channels in the image (3 for RGB, 1 for grayscale)
    api_key : str, optional
        API key for accessing the server
    headers : Dict[str, str], optional
        headers to include in the request, default is None
    img_format : str
        image format (png, jpg, etc.), default is "png"
    """

    def __init__(
        self,
        url: str,
        channels: int = 3,
        api_key: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        img_format: str = "png",
    ) -> None:
        self.url = url
        self.api_key = api_key
        self.headers: Dict[str, str] = headers if headers else {}
        self.channels = channels
        self.img_format = img_format

    def download_tile(self, tile: Tile, output_path: PathLike) -> None:
        """Download the tile from the server and save it to the output path.

        Parameters
        ----------
        tile : Tile
            tile object to be downloaded
        output_path : Union[str, Path]
            path to save the downloaded tile

        Raises
        ------
        ValueError
            if the request fails
        """
        url = self.format_url(tile)
        file_path = self.format_file_path(tile, output_path)

        response = requests.get(url, stream=True, headers=self.headers)
        if response.status_code == 200:
            with open(file_path, "wb") as file:
                file.write(response.content)
        else:
            raise ValueError(f"Failed to download tile: {response.status_code}")

    def download_tile_as_image(self, tile: Tile) -> np.ndarray:
        """Download the tile from the server and return the image as a numpy array.

        Parameters
        ----------
        tile : Tile
            tile to download

        Returns
        -------
        np.ndarray
            an array representing the image

        Raises
        ------
        ValueError
            if the request fails or the image cannot be decoded
        """
        url = self.format_url(tile)
        response = requests.get(url, stream=True, headers=self.headers)
        if response.status_code == 200:
            raw = np.asarray(bytearray(response.content), dtype="uint8")
            decoded = cv2.imdecode(
                raw, cv2.IMREAD_COLOR if self.channels == 3 else cv2.IMREAD_GRAYSCALE
            )
            if decoded is None:
                raise ValueError(f"Failed to decode tile image from {url}")
            return decoded
        raise ValueError(f"Failed to download tile: {response.status_code}")

    def load_image(self, tile: Tile, output_path: PathLike) -> np.ndarray:
        """Load a tile image from the specified output path.

        Parameters
        ----------
        tile : Tile
            Tile to load
        output_path : Union[str, Path]
            Path where the tile is saved

        Returns
        -------
        np.ndarray
            An array representing the loaded image
        """
        file_path = self.format_file_path(tile, output_path)
        image = cv2.imread(
            file_path, cv2.IMREAD_COLOR if self.channels == 3 else cv2.IMREAD_GRAYSCALE
        )
        if image is None:
            raise FileNotFoundError(f"Failed to read tile image at {file_path}")
        return image

    def download_tile_and_save_as_image(
        self, tile: Tile, output_path: PathLike
    ) -> np.ndarray:
        """Download a tile from the server and save it to the output path, returning the image.

        Parameters
        ----------
        tile : Tile
            Tile object to be downloaded
        output_path : Union[str, Path]
            Path to save the downloaded tile

        Returns
        -------
        np.ndarray
            An array representing the downloaded image

        Raises
        ------
        ValueError
            If the request fails
        """
        self.download_tile(tile, output_path)
        return self.load_image(tile, output_path)

    def format_url(self, tile: Tile) -> str:
        """Format the URL for downloading the tile.

        Parameters
        ----------
        tile : Tile
            tile to download

        Returns
        -------
        str
            formatted URL
        """
        return self.url.format(
            x=tile.x, y=tile.y, z=tile.zoom_level, api_key=self.api_key
        )

    def format_file_path(self, tile: Tile, output_path: PathLike) -> str:
        """Format the file path for saving the tile.

        Parameters
        ----------
        tile : Tile
            tile to download
        output_path : Union[str, Path]
            directory to save the tile in

        Returns
        -------
        str
            file path
        """
        return os.path.join(str(output_path), f"{tile.file_name}.{self.img_format}")

    def download_tiles(self, tiles: List[Tile], output_path: PathLike) -> None:
        Path(output_path).mkdir(parents=True, exist_ok=True)
        for tile in tqdm(tiles, desc="Downloading", total=len(tiles)):
            self.download_tile(tile, output_path)


class FlightZoneDownloader:
    """Class for downloading a flight zone from a TMS server.

    Parameters
    ----------
    tile_downloader : TileDownloader
        tile downloader object able to download tiles
    flight_zone : FlightZone
        flight zone to download
    """

    AVAILABLE_FORMATS = ["tiff", "tif", "png", "jpg", "jpeg"]
    AVAILABE_FORMATS = AVAILABLE_FORMATS  # backwards-compat alias

    def __init__(self, tile_downloader: TileDownloader, flight_zone: FlightZone) -> None:
        self.tile_downloader = tile_downloader
        self.flight_zone = flight_zone

    def download_flight_zone(self, zoom_level: int, output_path: PathLike) -> None:
        """Download the tiles for the flight zone.

        Parameters
        ----------
        zoom_level : int
            zoom level of the tiles
        output_path : Union[str, Path]
            path to save the downloaded tiles
        """
        tiles = self.flight_zone.tiles(zoom_level)
        self.tile_downloader.download_tiles(tiles, output_path)

    def download_tiles_and_save_as_mosaic(
        self, zoom_level: int, output_path: PathLike, mosaic_format: str = "png"
    ) -> None:
        """Download the tiles for the flight zone and save them as a mosaic.

        This will download the tiles as a set of images and then combine them into a
        single mosaic image. The output path will have the following structure::

            output_path/
            ├── tiles/
            │   ├── x_y_z.png
            │   ├── ...
            │   └── x_y_z.png
            └── mosaic.<mosaic_format>

        Parameters
        ----------
        zoom_level : int
            zoom level of the tiles
        output_path : Union[str, Path]
            path to save the mosaic
        mosaic_format : str
            format of the mosaic (png, jpg, tiff, etc.), default is "png"
        """
        out_dir = Path(output_path)
        tiles_path: Path = out_dir / "tiles"
        tiles_path.mkdir(parents=True, exist_ok=True)

        tiles, indices = self.flight_zone.tiles_with_indices(zoom_level)
        tile_size = tiles[0].tile_size
        # Calculate the size of the mosaic
        width_in_pixels, height_in_pixels = self.flight_zone.size_in_pixels(
            zoom_level, tile_size
        )
        mosaic: np.ndarray
        if self.tile_downloader.channels == 3:
            mosaic = np.zeros((height_in_pixels, width_in_pixels, 3), dtype=np.uint8)
        else:
            mosaic = np.zeros((height_in_pixels, width_in_pixels), dtype=np.uint8)

        for tile, index in tqdm(
            zip(tiles, indices), total=len(tiles), desc="Downloading"
        ):
            image = self.tile_downloader.download_tile_and_save_as_image(
                tile, tiles_path
            )
            i, j = index  # i is the x coordinate, j is the y coordinate
            mosaic[
                j * tile_size : (j + 1) * tile_size, i * tile_size : (i + 1) * tile_size
            ] = image

        self.save_mosaic(
            mosaic, str(out_dir / f"mosaic.{mosaic_format}"), zoom_level=zoom_level
        )

    def download_flight_zone_as_mosaic(self, zoom_level: int) -> np.ndarray:
        """Download the tiles for the flight zone as a mosaic.

        Parameters
        ----------
        zoom_level : int
            zoom level of the tiles
        Returns
        -------
        np.ndarray
            mosaic image as a numpy array of the flight zone
        """
        tiles, indices = self.flight_zone.tiles_with_indices(zoom_level)
        tile_size = tiles[0].tile_size
        # Calculate the size of the mosaic
        width_in_pixels, height_in_pixels = self.flight_zone.size_in_pixels(
            zoom_level, tile_size
        )
        mosaic: np.ndarray
        if self.tile_downloader.channels == 3:
            mosaic = np.zeros((height_in_pixels, width_in_pixels, 3), dtype=np.uint8)
        else:
            mosaic = np.zeros((height_in_pixels, width_in_pixels), dtype=np.uint8)

        for tile, index in tqdm(
            zip(tiles, indices), total=len(tiles), desc="Downloading"
        ):
            image = self.tile_downloader.download_tile_as_image(tile)
            i, j = index  # i is the x coordinate, j is the y coordinate
            mosaic[
                j * tile_size : (j + 1) * tile_size, i * tile_size : (i + 1) * tile_size
            ] = image

        return mosaic

    def calculate_mosaic_size(self, zoom_level: int) -> Tuple[int, int]:
        """Calculate the size of the mosaic in tiles.

        When the flight zone is not aligned with the tiles, the mosaic size will be larger
        than the flight zone size.

        Parameters
        ----------
        zoom_level : int
            zoom level of the tiles

        Returns
        -------
        Tuple[int, int]
            mosaic size (width in tiles, height in tiles)
        """
        top_left = Tile.from_lat_long(
            lat=self.flight_zone.top_left_lat,
            long=self.flight_zone.top_left_long,
            zoom_level=zoom_level,
        )
        bottom_right = Tile.from_lat_long(
            lat=self.flight_zone.bottom_right_lat,
            long=self.flight_zone.bottom_right_long,
            zoom_level=zoom_level,
        )
        x0, x1 = sorted([top_left.x, bottom_right.x])
        y0, y1 = sorted([top_left.y, bottom_right.y])
        width = x1 - x0 + 1
        height = y1 - y0 + 1
        return width, height

    def save_mosaic(
        self,
        mosaic: np.ndarray,
        output_path: PathLike,
        zoom_level: Optional[int] = None,
    ) -> None:
        """Save the mosaic to a file.

        Parameters
        ----------
        mosaic : np.ndarray
            mosaic np array to save
        output_path : Union[str, Path]
            output path where the mosaic will be saved including the format
        zoom_level : int, optional
            zoom level used to align GeoTIFF bounds to the actual tile grid
        """
        out_str = str(output_path)
        file_format = out_str.split(".")[-1].lower()
        if file_format not in self.AVAILABLE_FORMATS:
            raise ValueError(
                f"Invalid format: {file_format}, must be one of {self.AVAILABLE_FORMATS}"
            )
        if file_format in ("tiff", "tif"):
            self.save_mosaic_as_geo_tiff(mosaic, out_str, zoom_level=zoom_level)
        else:
            self.save_mosaic_as_image(mosaic, out_str)

    def save_mosaic_as_image(self, mosaic: np.ndarray, output_path: PathLike) -> None:
        """Save the mosaic as an image.

        Parameters
        ----------
        mosaic : np.ndarray
            mosaic
        output_path : Union[str, Path]
            output path
        """
        out_path = Path(output_path)
        if not out_path.parent.exists():
            raise ValueError(f"Output path {output_path} does not exist")
        cv2.imwrite(str(out_path), mosaic)

    def save_mosaic_as_geo_tiff(
        self,
        mosaic: np.ndarray,
        output_path: PathLike,
        zoom_level: Optional[int] = None,
    ) -> None:
        """Save the mosaic as a north-up GeoTIFF file.

        Parameters
        ----------
        mosaic : np.ndarray
            mosaic image, shape (H, W, C) or (H, W)
        output_path : Union[str, Path]
            output path
        zoom_level : int, optional
            if provided, aligns georeferencing bounds to the actual downloaded
            tile grid extent rather than the unaligned flight_zone corners
        """
        out_path = Path(output_path)
        if not out_path.parent.exists():
            raise ValueError(f"Output path {output_path} does not exist")

        if mosaic.ndim == 2:
            mosaic_chw = mosaic[np.newaxis, :, :]
        else:
            mosaic_chw = np.transpose(mosaic, (2, 0, 1))  # HWC -> CHW

        count, height, width = mosaic_chw.shape

        if zoom_level is not None:
            tl_tile = self.flight_zone.top_left_tile(zoom_level)
            br_tile = self.flight_zone.bottom_right_tile(zoom_level)
            tl_lat, tl_long = tl_tile.lat, tl_tile.long
            br_corner = br_tile.bottom_right_corner
            br_lat, br_long = br_corner.lat, br_corner.long
        else:
            tl_lat = self.flight_zone.top_left_lat
            tl_long = self.flight_zone.top_left_long
            br_lat = self.flight_zone.bottom_right_lat
            br_long = self.flight_zone.bottom_right_long

        xres = (br_long - tl_long) / width
        yres = (tl_lat - br_lat) / height

        # North-up raster: anchor at top-left (tl_long, tl_lat) with negative y scale
        transform = Affine.translation(tl_long, tl_lat) @ Affine.scale(xres, -yres)

        with rasterio.open(
            str(out_path),
            "w",
            driver="GTiff",
            width=width,
            height=height,
            count=count,
            dtype=mosaic_chw.dtype,
            crs="EPSG:4326",
            transform=transform,
        ) as dst:
            dst.write(mosaic_chw, indexes=list(range(1, count + 1)))
