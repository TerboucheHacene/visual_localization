"""Native image resizing, tensor conversion, and match visualization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch


def compute_resized_dimensions(
    width: int, height: int, resize: Sequence[int]
) -> Tuple[int, int]:
    """Compute target ``(new_width, new_height)`` from a 1- or 2-element resize spec.

    Parameters
    ----------
    width : int
        Original image width in pixels.
    height : int
        Original image height in pixels.
    resize : Sequence[int]
        Either ``(max_edge,)`` to scale the longest edge while preserving aspect ratio
        (``-1`` keeps the original dimensions), or ``(target_width, target_height)``.

    Returns
    -------
    Tuple[int, int]
        Computed ``(new_width, new_height)``.
    """
    if len(resize) == 0 or len(resize) > 2:
        raise ValueError(
            f"resize must contain 1 or 2 integers, got {len(resize)} elements."
        )
    if len(resize) == 1:
        target = int(resize[0])
        if target == -1:
            return width, height
        if target <= 0:
            raise ValueError(
                f"Single resize value must be positive or -1, got {target}."
            )
        scale = target / float(max(height, width))
        return int(round(width * scale)), int(round(height * scale))
    return int(resize[0]), int(resize[1])


def image_to_tensor(
    image: np.ndarray,
    device: Union[str, torch.device],
    channels: int = 3,
    is_bgr: bool = True,
) -> torch.Tensor:
    """Convert a 2D grayscale or 3D OpenCV image array into a ``(1, C, H, W)`` float tensor.

    Pixel values are scaled to ``[0.0, 1.0]`` when ``image`` is an integer array (or has
    values above ``1.0``).

    Parameters
    ----------
    image : np.ndarray
        Input image of shape ``(H, W)`` or ``(H, W, 3)``.
    device : Union[str, torch.device]
        Target PyTorch device.
    channels : int, optional
        Desired output channel count (``3`` for RGB or ``1`` for grayscale), by default ``3``.
    is_bgr : bool, optional
        Whether a 3-channel input is in OpenCV BGR order (converted to RGB when
        ``channels == 3``), by default ``True``.

    Returns
    -------
    torch.Tensor
        Float32 tensor of shape ``(1, channels, H, W)`` on ``device``.
    """
    if channels not in (1, 3):
        raise ValueError(f"channels must be 1 or 3, got {channels}.")

    arr = image
    if arr.ndim == 2:
        if channels == 3:
            arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3:
        if arr.shape[2] == 1:
            if channels == 3:
                arr = np.repeat(arr, 3, axis=2)
            else:
                arr = arr[:, :, 0]
        elif arr.shape[2] == 3:
            if channels == 3 and is_bgr:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            elif channels == 1:
                code = cv2.COLOR_BGR2GRAY if is_bgr else cv2.COLOR_RGB2GRAY
                arr = cv2.cvtColor(arr, code)
        elif arr.shape[2] == 4:
            if channels == 3:
                code = cv2.COLOR_BGRA2RGB if is_bgr else cv2.COLOR_RGBA2RGB
                arr = cv2.cvtColor(arr, code)
            else:
                code = cv2.COLOR_BGRA2GRAY if is_bgr else cv2.COLOR_RGBA2GRAY
                arr = cv2.cvtColor(arr, code)
        else:
            raise ValueError(f"Unsupported channel count: {arr.shape[2]}")
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}.")

    tensor = torch.from_numpy(np.ascontiguousarray(arr)).float()
    if np.issubdtype(image.dtype, np.integer) or float(tensor.max().item()) > 1.0:
        tensor = tensor / 255.0

    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    else:
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


def _ensure_bgr_uint8(image: np.ndarray) -> np.ndarray:
    """Convert a 2D grayscale or 3D BGR image into a contiguous 3-channel uint8 BGR copy."""
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 3:
        bgr = image.copy()
    elif image.ndim == 3 and image.shape[2] == 1:
        bgr = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    else:
        raise ValueError(f"Unsupported image shape for visualization: {image.shape}")
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)
    return bgr


def make_matching_plot(
    image0: np.ndarray,
    image1: np.ndarray,
    kpts0: Union[np.ndarray, torch.Tensor],
    kpts1: Union[np.ndarray, torch.Tensor],
    mkpts0: Union[np.ndarray, torch.Tensor],
    mkpts1: Union[np.ndarray, torch.Tensor],
    color: np.ndarray,
    text: Union[str, Sequence[str]] = "",
    path: Optional[Union[str, Path]] = None,
    show_keypoints: bool = False,
    margin: int = 10,
    small_text: Sequence[str] = (),
) -> np.ndarray:
    """Render a side-by-side OpenCV visualization of matched keypoints between two images.

    Accepts both 2D grayscale and 3D BGR images.

    Parameters
    ----------
    image0 : np.ndarray
        Left image (query).
    image1 : np.ndarray
        Right image (reference satellite tile).
    kpts0 : np.ndarray
        All detected keypoints in ``image0``, shape ``(N0, 2)``.
    kpts1 : np.ndarray
        All detected keypoints in ``image1``, shape ``(N1, 2)``.
    mkpts0 : np.ndarray
        Matched keypoints in ``image0``, shape ``(M, 2)``.
    mkpts1 : np.ndarray
        Matched keypoints in ``image1``, shape ``(M, 2)``.
    color : np.ndarray
        RGBA or RGB colors in ``[0, 1]`` for each match, shape ``(M, 3)`` or ``(M, 4)``.
    text : Union[str, Sequence[str]], optional
        Header text lines drawn in the top-left corner, by default ``""``.
    path : Optional[Union[str, Path]], optional
        If provided, also writes the rendered image to disk, by default ``None``.
    show_keypoints : bool, optional
        Whether to draw all unmatched/detected keypoints as small dots, by default ``False``.
    margin : int, optional
        White horizontal gap in pixels between ``image0`` and ``image1``, by default ``10``.
    small_text : Sequence[str], optional
        Footer text lines drawn in the bottom-left corner, by default ``()``.

    Returns
    -------
    np.ndarray
        Rendered BGR ``uint8`` visualization image.
    """
    bgr0 = _ensure_bgr_uint8(image0)
    bgr1 = _ensure_bgr_uint8(image1)
    h0, w0 = bgr0.shape[:2]
    h1, w1 = bgr1.shape[:2]
    canvas_h = max(h0, h1)
    canvas_w = w0 + margin + w1

    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)
    canvas[:h0, :w0] = bgr0
    canvas[:h1, w0 + margin : w0 + margin + w1] = bgr1

    if show_keypoints:
        pts0 = np.round(np.asarray(kpts0)).astype(int)
        pts1 = np.round(np.asarray(kpts1)).astype(int)
        for x, y in pts0:
            cv2.circle(canvas, (int(x), int(y)), 2, (0, 0, 0), -1, lineType=cv2.LINE_AA)
            cv2.circle(
                canvas, (int(x), int(y)), 1, (255, 255, 255), -1, lineType=cv2.LINE_AA
            )
        for x, y in pts1:
            px = int(x) + w0 + margin
            cv2.circle(canvas, (px, int(y)), 2, (0, 0, 0), -1, lineType=cv2.LINE_AA)
            cv2.circle(
                canvas, (px, int(y)), 1, (255, 255, 255), -1, lineType=cv2.LINE_AA
            )

    m0 = np.round(np.asarray(mkpts0)).astype(int)
    m1 = np.round(np.asarray(mkpts1)).astype(int)
    colors_arr = np.asarray(color)
    for idx in range(len(m0)):
        rgba = colors_arr[idx]
        # Convert matplotlib RGB(A) [0, 1] to OpenCV BGR [0, 255]
        bgr_color = (
            int(round(float(rgba[2]) * 255)),
            int(round(float(rgba[1]) * 255)),
            int(round(float(rgba[0]) * 255)),
        )
        pt0 = (int(m0[idx, 0]), int(m0[idx, 1]))
        pt1 = (int(m1[idx, 0]) + w0 + margin, int(m1[idx, 1]))
        cv2.line(canvas, pt0, pt1, bgr_color, 1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, pt0, 2, bgr_color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, pt1, 2, bgr_color, -1, lineType=cv2.LINE_AA)

    scale = max(canvas_h / 480.0, 0.5)
    font = cv2.FONT_HERSHEY_DUPLEX
    text_lines = [text] if isinstance(text, str) and text else list(text)
    if isinstance(text, str) and not text:
        text_lines = []

    line_h = int(round(32 * scale))
    for i, line in enumerate(text_lines):
        pos = (int(round(8 * scale)), int(round(28 * scale)) + i * line_h)
        cv2.putText(
            canvas,
            line,
            pos,
            font,
            0.8 * scale,
            (0, 0, 0),
            max(2, int(round(2 * scale))),
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            line,
            pos,
            font,
            0.8 * scale,
            (255, 255, 255),
            max(1, int(round(1 * scale))),
            cv2.LINE_AA,
        )

    small_line_h = int(round(18 * scale))
    for i, line in enumerate(reversed(list(small_text))):
        pos = (
            int(round(8 * scale)),
            canvas_h - int(round(10 * scale)) - i * small_line_h,
        )
        cv2.putText(
            canvas,
            line,
            pos,
            font,
            0.45 * scale,
            (0, 0, 0),
            max(2, int(round(1.5 * scale))),
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            line,
            pos,
            font,
            0.45 * scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), canvas)

    return canvas
