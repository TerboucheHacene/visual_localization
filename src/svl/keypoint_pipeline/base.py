from abc import ABC, abstractmethod
from typing import Sequence, Tuple

import cv2
import numpy as np

from svl.keypoint_pipeline.typing import ImageKeyPoints


class KeyPointDescriptor(ABC):
    """Abstract class for keypoint descriptors."""

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def describe_keypoints(self, image: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        """
        Describe keypoints in an image.

        Parameters
        ----------
        image : np.ndarray
            image to describe keypoints in
        keypoints : np.ndarray
            keypoints to describe

        Returns
        -------
        np.ndarray
            descriptors
        """


class KeyPointDetector(ABC):
    """Abstract class for keypoint detectors."""

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def detect_keypoints(self, image: np.ndarray) -> np.ndarray:
        """
        Detect keypoints in an image.

        Parameters
        ----------
        image : np.ndarray
            image to detect keypoints in

        Returns
        -------
        np.ndarray
            keypoints
        """

    def _keypoints_to_array(self, keypoints: Sequence[cv2.KeyPoint]) -> np.ndarray:
        return np.array([kp.pt for kp in keypoints], dtype=np.float32)


class CombinedKeyPointAlgorithm(ABC):
    """Abstract class for combined keypoint detection and description."""

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def detect_keypoints(self, image: np.ndarray) -> np.ndarray:
        """
        Detect keypoints in an image.

        Parameters
        ----------
        image : np.ndarray
            image to detect keypoints in

        Returns
        -------
        np.ndarray
            keypoints
        """

    @abstractmethod
    def describe_keypoints(self, image: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        """
        Describe keypoints in an image.

        Parameters
        ----------
        image : np.ndarray
            image to describe keypoints in
        keypoints : np.ndarray
            keypoints to describe

        Returns
        -------
        np.ndarray
            descriptors
        """

    @abstractmethod
    def detect_and_describe_keypoints(self, image: np.ndarray) -> ImageKeyPoints:
        """
        Detect and describe keypoints in an image.

        Parameters
        ----------
        image : np.ndarray
            image to detect and describe keypoints in

        Returns
        -------
        ImageKeyPoints
            keypoints and descriptors
        """


class KeyPointMatcher(ABC):
    """Abstract class for keypoint matchers."""

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def match_keypoints(
        self, keypoints_1: ImageKeyPoints, keypoints_2: ImageKeyPoints
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Match keypoints between two sets of descriptors.

        Parameters
        ----------
        keypoints_1 : ImageKeyPoints
            keypoints and descriptors from the first image
        keypoints_2 : ImageKeyPoints
            keypoints and descriptors from the second image

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            matches and confidence scores
        """
