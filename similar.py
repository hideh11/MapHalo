"""Find other copies of one round map pin in a single RGB screenshot."""

from __future__ import annotations

import cv2
import numpy as np


def _ring(radius: int) -> np.ndarray:
    """Contrast the white rim with its interior, ignoring the layer badge."""
    half = radius + max(2, round(radius * 0.14))
    y, x = np.mgrid[-half : half + 1, -half : half + 1]
    d = np.hypot(x, y) / radius
    visible = (x < 0.12 * radius) | (y < 0.12 * radius)
    # A browser can scale the marker while keeping the outline 3 px wide.
    rim = np.clip(1.55 - np.abs(d - 1) * max(13, radius / 2), 0, 1) * visible
    inside = (d > 0.58) & (d < 0.79) & visible
    return (rim / rim.sum() - inside / inside.sum()).astype(np.float32)


def _locate_seed(white: np.ndarray, x: int, y: int) -> tuple[int, int, int]:
    """Estimate the center and radius near a possibly off-center click."""
    top, left = max(0, y - 70), max(0, x - 70)
    patch = white[top : y + 71, left : x + 71]
    yy, xx = np.indices(patch.shape)
    distance = np.hypot(xx + left - x, yy + top - y)
    best = 0.49
    seed = None
    for radius in range(9, 42):
        score = cv2.filter2D(patch, cv2.CV_32F, _ring(radius), borderType=cv2.BORDER_CONSTANT)
        score -= 0.07 * distance / radius
        score[distance > 0.75 * radius] = -1
        _, peak, _, (cx, cy) = cv2.minMaxLoc(score)
        if peak > best:
            best, seed = peak, (cx + left, cy + top, radius)
    if seed is None:
        raise ValueError("흰색 원형 테두리가 보이는 핀의 가운데를 클릭해 주세요.")
    return seed


def _icon_matches(a: np.ndarray, b: np.ndarray) -> bool:
    """Compare opaque artwork separately from the common border and terrain."""
    centered_a = a - a.mean(axis=0)
    centered_b = b - b.mean(axis=0)
    energy = np.sqrt(np.mean(centered_a**2) * np.mean(centered_b**2))
    # Similar silhouettes can be different items. Check color as well as shape.
    error = np.mean((a - b) ** 2)
    if error > 45**2:
        return False
    if energy < 10**2:
        return bool(error < 19**2)
    return bool(np.mean(centered_a * centered_b) >= 0.72 * energy)


def similar_pins(marked: np.ndarray, x: float, y: float) -> list[tuple[float, float]]:
    """Return centers of matching pins at the clicked pin's display scale.

    Candidates are sorted top to bottom. Occlusions and visually identical
    items need review. The screenshot is never modified.
    """
    if (
        not isinstance(marked, np.ndarray)
        or marked.dtype != np.uint8
        or marked.ndim != 3
        or marked.shape[2] != 3
    ):
        raise ValueError("이미지를 8비트 RGB 형식으로 불러와 주세요.")
    h, w = marked.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("지도 안의 핀을 클릭해 주세요.")
    white = cv2.inRange(marked, (207, 207, 207), (255, 255, 255))
    white = cv2.GaussianBlur(white, (3, 3), 0.6).astype(np.float32) / 255
    cx, cy, radius = _locate_seed(white, round(x), round(y))
    half = round(radius * 0.64)
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    core = (xx**2 + yy**2 <= half**2) & (xx + yy < radius * 0.72)

    def icon(px, py):
        patch = marked[py - half : py + half + 1, px - half : px + half + 1]
        return patch[core].astype(np.float32)

    if min(cx, cy, w - cx - 1, h - cy - 1) < half:
        raise ValueError("가장자리에서 잘리지 않은 핀을 선택해 주세요.")
    sample = icon(cx, cy)
    score = cv2.filter2D(white, cv2.CV_32F, _ring(radius), borderType=cv2.BORDER_CONSTANT)
    neighborhood = np.ones((2 * half + 1, 2 * half + 1), np.uint8)
    peaks = (score >= 0.47) & (score == cv2.dilate(score, neighborhood))
    pins = [(float(cx), float(cy))]
    peaks[cy - half : cy + half + 1, cx - half : cx + half + 1] = False
    for py, px in np.argwhere(peaks):
        if not peaks[py, px] or min(px, py, w - px - 1, h - py - 1) < half:
            continue
        if _icon_matches(sample, icon(px, py)):
            pins.append((float(px), float(py)))
            # A flat maximum must not contribute several copies of one pin.
            peaks[py - half : py + half + 1, px - half : px + half + 1] = False
    return sorted(pins, key=lambda p: (p[1], p[0]))
