from typing import Callable, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from svl.tms.data_structures import CameraModel, DroneImage
from svl.utils.image import compute_resized_dimensions


def get_intrinsics(camera_model: CameraModel, scale: float = 1.0) -> np.ndarray:
    """
    Get the intrinsics matrix of a camera model.

    Parameters
    ----------
    camera_model : CameraModel
        the camera model
    scale : float
        the scale factor to apply to the focal length, default is 1.0

    Returns
    -------
    np.ndarray
        the intrinsics matrix
    """
    intrinsics = np.array(
        [
            [camera_model.focal_length_px / scale, 0, camera_model.principal_point_x],
            [0, camera_model.focal_length_px / scale, camera_model.principal_point_y],
            [0, 0, 1],
        ]
    )
    return intrinsics


def rotation_matrix_from_angles(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Compute the rotation matrix from the roll, pitch, and yaw angles.

    Parameters
    ----------
    roll : float
        the roll angle
    pitch : float
        the pitch angle
    yaw : float
        the yaw angle

    Returns
    -------
    np.ndarray
        the rotation matrix
    """
    from scipy.spatial.transform import Rotation

    r = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True).as_matrix()
    return r


class QueryProcessor:
    """Class to process the query image.

    Parameters
    ----------
    processings : Sequence[str], optional
        the list of processings to apply to the query image, by default None
    size : Sequence[int], optional
        the size of the query image, by default None
    camera_model : CameraModel, optional
        the camera model of the query image, by default None
    satellite_resolution : float, optional
        the resolution of the satellite image, by default None
    yaw_source : str, optional
        source of yaw angle ("gimbal" or "flight"), by default "gimbal"
    yaw_offset_deg : float, optional
        constant yaw calibration offset in degrees, by default 0.0
    """

    def __init__(
        self,
        processings: Optional[Sequence[str]] = None,
        size: Optional[Sequence[int]] = None,
        camera_model: Optional[CameraModel] = None,
        satellite_resolution: Optional[float] = None,
        yaw_source: str = "gimbal",
        yaw_offset_deg: float = 0.0,
    ) -> None:
        if yaw_source not in ("gimbal", "flight"):
            raise ValueError(
                f"Invalid yaw_source '{yaw_source}'; expected 'gimbal' or 'flight'."
            )
        self.size = size
        self.camera_model = camera_model
        self.satellite_resolution = satellite_resolution
        self.yaw_source = yaw_source
        self.yaw_offset_deg = yaw_offset_deg
        self.fcts: Dict[str, Callable[[DroneImage], DroneImage]] = {
            "resize": self.resize_image,
            "warp": self.warp_image,
        }
        self.processings = list(processings) if processings is not None else None

    def __call__(self, query: DroneImage) -> DroneImage:
        """
        Process the query image.

        Parameters
        ----------
        query : DroneImage
            the query image

        Returns
        -------
        DroneImage
            the processed query image
        """
        query.valid_mask = None
        if self.processings is None:
            return query
        for processing in self.processings:
            if processing in self.fcts:
                query = self.fcts[processing](query)
        return query

    def resize_image(self, query: DroneImage) -> DroneImage:
        """Resize the query image.

        If the size is provided, the query image is resized to the given size. If the
        camera model and the satellite resolution are provided, the query image is resized
        to the same meters per pixel as the satellite image.

        Parameters
        ----------
        query : DroneImage
            the query image

        Returns
        -------
        DroneImage
            the resized query image
        """
        if query.image is None:
            raise ValueError("query.image must be loaded before resizing.")
        image = query.image
        if self.size is not None:
            height, width = image.shape[:2]
            new_width, new_height = compute_resized_dimensions(width, height, self.size)
            resized_image = cv2.resize(
                image, (new_width, new_height), interpolation=cv2.INTER_AREA
            )
            query.image = resized_image

        elif (
            self.camera_model is not None
            and self.satellite_resolution is not None
            and query.geo_point is not None
        ):
            new_size = self.compute_resize_shape(
                self.camera_model, query.geo_point.altitude, self.satellite_resolution
            )
            resized_image = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
            query.image = resized_image

        return query

    def compute_resize_scale(
        self,
        camera_model: CameraModel,
        altitude: float,
        satellite_resolution: float,
    ) -> float:
        """Compute the resize scale to resize the query image to the same resolution
        as the satellite image.

        Parameters
        ----------
        camera_model : CameraModel
            the camera model of the query image
        altitude : float
            the altitude of the query image
        satellite_resolution : float
            the resolution of the satellite image

        Returns
        -------
        float
            the resize scale
        """
        # hvof_m = 2 * altitude * np.tan(hfov / 2)
        hvof_m = 2 * altitude * np.tan(camera_model.hfov_rad / 2)
        # resolution = hvof_m / width
        drone_resolution = hvof_m / camera_model.resolution_width
        # Compute the resize scale
        resize_scale = float(drone_resolution / satellite_resolution)
        return resize_scale

    def compute_resize_shape(
        self,
        camera_model: CameraModel,
        altitude: float,
        satellite_resolution: float,
    ) -> Tuple[int, int]:
        """Resize the query image to the same resolution as the satellite image.

        Parameters
        ----------
        camera_model : CameraModel
            the camera model of the query image
        altitude : float
            the altitude of the query image
        satellite_resolution : float
            the resolution of the satellite image

        Returns
        -------
        Tuple[int, int]
            the new size of the query image
        """
        scale = self.compute_resize_scale(camera_model, altitude, satellite_resolution)
        resize_shape = (
            int(round(camera_model.resolution_width * scale)),
            int(round(camera_model.resolution_height * scale)),
        )
        return resize_shape

    def warp_image(self, query: DroneImage) -> DroneImage:
        """Rotate the query image to north-up alignment with the satellite map.

        Uses the camera gimbal heading (``yaw_source="gimbal"``, default) or drone
        body heading (``yaw_source="flight"``) plus optional ``yaw_offset_deg``
        (default ``0.0``). In DJI/NED convention, positive yaw is clockwise from
        North, so north-up alignment rotates the image clockwise by ``yaw``
        (``-yaw`` in OpenCV's counter-clockwise ``getRotationMatrix2D`` convention)
        around the current image center while expanding the canvas so no pixels
        are clipped and pixel GSD is preserved.

        Parameters
        ----------
        query : DroneImage
            the drone image to be warped

        Returns
        -------
        DroneImage
            the warped query image
        """
        if query.image is None:
            raise ValueError("query.image must be loaded before warping.")
        if self.yaw_source == "gimbal":
            if query.camera_orientation is None:
                raise ValueError("camera_orientation is missing on query DroneImage.")
            yaw_deg = float(query.camera_orientation.yaw) + self.yaw_offset_deg
        else:
            if query.drone_orientation is None:
                raise ValueError("drone_orientation is missing on query DroneImage.")
            yaw_deg = float(query.drone_orientation.yaw) + self.yaw_offset_deg

        # Preserve current pixel scale when "resize" is in processings; otherwise
        # apply GSD-matched scaling if camera_model and satellite_resolution are set.
        scale = 1.0
        has_resize = self.processings is not None and "resize" in self.processings
        camera_model = query.camera_model or self.camera_model
        if (
            not has_resize
            and camera_model is not None
            and self.satellite_resolution is not None
            and query.geo_point is not None
        ):
            scale = self.compute_resize_scale(
                camera_model, query.geo_point.altitude, self.satellite_resolution
            )

        height, width = query.image.shape[:2]
        cx, cy = width / 2.0, height / 2.0
        rot_mat = cv2.getRotationMatrix2D((cx, cy), -yaw_deg, scale)
        cos_a = abs(rot_mat[0, 0])
        sin_a = abs(rot_mat[0, 1])
        new_width = int(np.round(height * sin_a + width * cos_a))
        new_height = int(np.round(height * cos_a + width * sin_a))
        rot_mat[0, 2] += new_width / 2.0 - cx
        rot_mat[1, 2] += new_height / 2.0 - cy

        border_val = (0, 0, 0) if query.image.ndim == 3 else (0,)
        warped_image = cv2.warpAffine(
            query.image,
            rot_mat,
            (new_width, new_height),
            flags=cv2.INTER_LINEAR,
            borderValue=border_val,
        )
        valid_mask = cv2.warpAffine(
            np.full((height, width), 255, dtype=np.uint8),
            rot_mat,
            (new_width, new_height),
            flags=cv2.INTER_NEAREST,
            borderValue=(0,),
        )
        valid_mask = cv2.erode(valid_mask, np.ones((15, 15), dtype=np.uint8))
        query.image = warped_image
        query.valid_mask = valid_mask
        return query
