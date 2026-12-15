import numpy as np

from svl.keypoint_pipeline.detection_and_description import ALIKEDAlgorithm
from svl.keypoint_pipeline.typing import ALIKEDConfig


def test_aliked_algorithm(image: np.ndarray):
    assert image.shape == (512, 512)

    config = ALIKEDConfig(max_keypoints=256)
    algorithm = ALIKEDAlgorithm(config)
    result = algorithm.detect_and_describe_keypoints(image)

    assert isinstance(result.keypoints, np.ndarray)
    assert isinstance(result.descriptors, np.ndarray)
    assert result.keypoints.ndim == 2 and result.keypoints.shape[1] == 2
    assert result.descriptors.ndim == 2 and result.descriptors.shape[1] == 128
    assert len(result.keypoints) == len(result.descriptors)
    assert result.image_size == [512, 512]
