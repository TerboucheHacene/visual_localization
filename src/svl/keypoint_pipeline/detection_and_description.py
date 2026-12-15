from __future__ import annotations

import kornia.feature as KF
import numpy as np
import torch

from svl.keypoint_pipeline.base import (
    CombinedKeyPointAlgorithm,
    KeyPointDescriptor,
    KeyPointDetector,
)
from svl.keypoint_pipeline.typing import (
    ALIKEDConfig,
    DeDoDeConfig,
    DISKConfig,
    ImageKeyPoints,
    XFeatConfig,
)
from svl.utils.image import image_to_tensor


@CombinedKeyPointAlgorithm.register
class ALIKEDAlgorithm(CombinedKeyPointAlgorithm):
    """ALIKED keypoint detector and descriptor powered by Kornia.

    Parameters
    ----------
    config : ALIKEDConfig
        Configuration for ALIKED.
    """

    def __init__(self, config: ALIKEDConfig) -> None:
        super().__init__()
        self.config = config
        self.device = torch.device(config.device)
        self.detector = KF.ALIKED.from_pretrained(
            model_name=config.model_name,
            max_num_keypoints=config.max_keypoints,
            detection_threshold=config.detection_threshold,
            nms_radius=config.nms_radius,
            device=self.device,
        ).eval()

    def detect_and_describe_keypoints(self, image: np.ndarray) -> ImageKeyPoints:
        """Detect and describe keypoints in an image using ALIKED."""
        tensor = image_to_tensor(image, self.device, channels=3)
        with torch.inference_mode():
            features = self.detector(tensor)[0]
        return ImageKeyPoints(
            keypoints=features.keypoints.detach().cpu().numpy().astype(np.float32),
            descriptors=features.descriptors.detach().cpu().numpy().astype(np.float32),
            scores=features.keypoint_scores.detach().cpu().numpy().astype(np.float32),
            image_size=[image.shape[0], image.shape[1]],
        )

    def detect_keypoints(self, image: np.ndarray) -> np.ndarray:
        """Detect keypoints in an image using ALIKED."""
        outputs = self.detect_and_describe_keypoints(image)
        assert isinstance(outputs.keypoints, np.ndarray)
        return outputs.keypoints

    def describe_keypoints(self, image: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "ALIKED does not support describing externally supplied keypoints."
        )


@CombinedKeyPointAlgorithm.register
class DISKAlgorithm(CombinedKeyPointAlgorithm):
    """DISK keypoint detector and descriptor powered by Kornia.

    Parameters
    ----------
    config : DISKConfig
        Configuration for DISK.
    """

    def __init__(self, config: DISKConfig) -> None:
        super().__init__()
        self.config = config
        self.device = torch.device(config.device)
        self.detector = KF.DISK.from_pretrained(
            checkpoint=config.checkpoint,
            device=self.device,
        ).eval()

    def detect_and_describe_keypoints(self, image: np.ndarray) -> ImageKeyPoints:
        """Detect and describe keypoints in an image using DISK."""
        tensor = image_to_tensor(image, self.device, channels=3)
        max_kpts = (
            None
            if self.config.max_keypoints is None or self.config.max_keypoints <= 0
            else self.config.max_keypoints
        )
        with torch.inference_mode():
            features = self.detector(
                tensor,
                n=max_kpts,
                window_size=self.config.window_size,
                score_threshold=self.config.score_threshold,
                pad_if_not_divisible=True,
            )[0]
        return ImageKeyPoints(
            keypoints=features.keypoints.detach().cpu().numpy().astype(np.float32),
            descriptors=features.descriptors.detach().cpu().numpy().astype(np.float32),
            scores=features.detection_scores.detach().cpu().numpy().astype(np.float32),
            image_size=[image.shape[0], image.shape[1]],
        )

    def detect_keypoints(self, image: np.ndarray) -> np.ndarray:
        """Detect keypoints in an image using DISK."""
        outputs = self.detect_and_describe_keypoints(image)
        assert isinstance(outputs.keypoints, np.ndarray)
        return outputs.keypoints

    def describe_keypoints(self, image: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "DISK does not support describing externally supplied keypoints."
        )


@CombinedKeyPointAlgorithm.register
class XFeatAlgorithm(CombinedKeyPointAlgorithm):
    """XFeat sparse keypoint detector and descriptor powered by Kornia.

    Parameters
    ----------
    config : XFeatConfig
        Configuration for XFeat.
    """

    def __init__(self, config: XFeatConfig) -> None:
        super().__init__()
        self.config = config
        self.device = torch.device(config.device)
        self.detector = (
            KF.XFeat.from_pretrained(
                top_k=config.max_keypoints,
                detection_threshold=config.detection_threshold,
            )
            .to(self.device)
            .eval()
        )

    def detect_and_describe_keypoints(self, image: np.ndarray) -> ImageKeyPoints:
        """Detect and describe keypoints in an image using XFeat."""
        tensor = image_to_tensor(image, self.device, channels=3)
        with torch.inference_mode():
            output = self.detector.detectAndCompute(
                tensor,
                top_k=self.config.max_keypoints,
                detection_threshold=self.config.detection_threshold,
            )[0]
        return ImageKeyPoints(
            keypoints=output["keypoints"].detach().cpu().numpy().astype(np.float32),
            descriptors=output["descriptors"].detach().cpu().numpy().astype(np.float32),
            scores=output["scores"].detach().cpu().numpy().astype(np.float32),
            image_size=[image.shape[0], image.shape[1]],
        )

    def detect_keypoints(self, image: np.ndarray) -> np.ndarray:
        """Detect keypoints in an image using XFeat."""
        outputs = self.detect_and_describe_keypoints(image)
        assert isinstance(outputs.keypoints, np.ndarray)
        return outputs.keypoints

    def describe_keypoints(self, image: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "XFeat does not support describing externally supplied keypoints."
        )


@CombinedKeyPointAlgorithm.register
class DeDoDeAlgorithm(CombinedKeyPointAlgorithm):
    """DeDoDe keypoint detector and descriptor powered by Kornia.

    Parameters
    ----------
    config : DeDoDeConfig
        Configuration for DeDoDe.
    """

    def __init__(self, config: DeDoDeConfig) -> None:
        super().__init__()
        self.config = config
        self.device = torch.device(config.device)
        amp_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.detector = (
            KF.DeDoDe.from_pretrained(
                detector_weights=config.detector_weights,
                descriptor_weights=config.descriptor_weights,
                amp_dtype=amp_dtype,
            )
            .to(self.device)
            .eval()
        )

    def detect_and_describe_keypoints(self, image: np.ndarray) -> ImageKeyPoints:
        """Detect and describe keypoints in an image using DeDoDe."""
        tensor = image_to_tensor(image, self.device, channels=3)
        with torch.inference_mode():
            kpts, scores, descs = self.detector(
                tensor,
                n=self.config.max_keypoints,
                pad_if_not_divisible=True,
            )
        # Convert DeDoDe's half-pixel centers (i + 0.5) to OpenCV/LightGlue pixel centers (i).
        kpts_np = (kpts[0].detach().cpu().numpy() - 0.5).astype(np.float32)
        return ImageKeyPoints(
            keypoints=kpts_np,
            descriptors=descs[0].detach().cpu().numpy().astype(np.float32),
            scores=scores[0].detach().cpu().numpy().astype(np.float32),
            image_size=[image.shape[0], image.shape[1]],
        )

    def detect_keypoints(self, image: np.ndarray) -> np.ndarray:
        """Detect keypoints in an image using DeDoDe."""
        outputs = self.detect_and_describe_keypoints(image)
        assert isinstance(outputs.keypoints, np.ndarray)
        return outputs.keypoints

    def describe_keypoints(self, image: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "DeDoDe does not support describing externally supplied keypoints."
        )


class GeneralKeypointAlgorithm(CombinedKeyPointAlgorithm):
    """General keypoint algorithm composing a separate detector and descriptor.

    Parameters
    ----------
    detector : KeyPointDetector
        keypoint detector
    descriptor : KeyPointDescriptor
        keypoint descriptor
    """

    def __init__(
        self, detector: KeyPointDetector, descriptor: KeyPointDescriptor
    ) -> None:
        super().__init__()
        self.detector = detector
        self.descriptor = descriptor

    def detect_keypoints(self, image: np.ndarray) -> np.ndarray:
        """Detect keypoints in an image using the configured detector."""
        return self.detector.detect_keypoints(image)

    def describe_keypoints(self, image: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        """Describe keypoints in an image using the configured descriptor."""
        return self.descriptor.describe_keypoints(image, keypoints)

    def detect_and_describe_keypoints(self, image: np.ndarray) -> ImageKeyPoints:
        """
        Detect and describe keypoints in an image using the configured detector and
        descriptor.

        Parameters
        ----------
        image : np.ndarray
            image to detect keypoints in

        Returns
        -------
        ImageKeyPoints
            keypoints with their descriptors
        """
        keypoints = self.detect_keypoints(image)
        descriptors = self.describe_keypoints(image, keypoints)
        return ImageKeyPoints(
            keypoints=keypoints,
            descriptors=descriptors,
            image_size=[image.shape[0], image.shape[1]],
        )
