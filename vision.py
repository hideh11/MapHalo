"""MapHalo image analysis. All input and output coordinates are in original pixels."""

from __future__ import annotations

import cv2
import numpy as np


def _gray(image: np.ndarray) -> np.ndarray:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 1
    ):
        raise ValueError("이미지를 8비트 RGB 형식으로 불러와 주세요.")
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _shifted(a: np.ndarray, b: np.ndarray) -> bool:
    """Check for shifted terrain, tolerating a minority of added objects."""
    if min(a.shape) < 32:
        return False
    # Large pans can move every feature outside the flow search window.
    h, w = a.shape
    ratio = min(1.0, 960 / max(w, h))
    size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    if min(size) >= 32:
        low_a = cv2.resize(a, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        low_b = cv2.resize(b, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        shift, response = cv2.phaseCorrelate(low_a - low_a.mean(), low_b - low_b.mean())
        if response > 0.45 and np.hypot(*shift) > 1.5:
            return True
    points = cv2.goodFeaturesToTrack(a, 750, 0.01, 12)
    if points is None or len(points) < 10:
        return False
    dest, ok, err = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(19, 19), maxLevel=4)
    good = (ok.ravel() == 1) & (err.ravel() < 10.0)
    if good.sum() < 10:
        return False
    src = points[good, 0]
    dst = dest[good, 0]
    transform, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.0)
    if transform is None or mask.sum() < max(10, 0.42 * len(src)):
        return False
    corners = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    delta = corners @ transform[:, :2].T + transform[:, 2] - corners
    return bool(np.linalg.norm(delta, axis=1).max() > 0.85)


def _pin_center(marked: np.ndarray, changed: np.ndarray) -> tuple[float, float]:
    """Prefer a white map pin rim to a box distorted by a cave badge."""
    h, w = changed.shape
    center = ((w - 1) / 2, (h - 1) / 2)
    white = cv2.inRange(marked, (210, 210, 210), (255, 255, 255))
    rim = cv2.findNonZero(cv2.bitwise_and(white, changed))
    if rim is None or len(rim) < 1.5 * min(h, w):
        return center
    (cx, cy), radius = cv2.minEnclosingCircle(rim)
    if not 0.33 * max(w, h) <= radius <= 0.55 * min(w, h):
        return center
    vectors = rim[:, 0] - [cx, cy]
    outer = vectors[np.linalg.norm(vectors, axis=1) >= radius * 0.83]
    sectors = np.floor(np.arctan2(outer[:, 1], outer[:, 0]) * (6 / np.pi)) % 12
    if len(np.unique(sectors)) < 9:
        return center
    return cx, cy


def detect_pins(clean: np.ndarray, marked: np.ndarray) -> list[tuple[float, float]]:
    """Find compact differences between aligned, cropped map captures.

    Results are candidates, not game object IDs. Overlaps, shadows, text and
    selection controls may require manual adjustment before starting tracking.
    """
    a, b = _gray(clean), _gray(marked)
    if a.shape != b.shape:
        raise ValueError("두 지도의 크기가 다릅니다. 같은 영역을 다시 캡처해 주세요.")
    diff = cv2.absdiff(clean, marked)
    strength = cv2.max(cv2.max(diff[:, :, 0], diff[:, :, 1]), diff[:, :, 2])
    mask = cv2.threshold(strength, 29, 255, cv2.THRESH_BINARY)[1]
    if cv2.countNonZero(mask) == 0:
        return []
    if cv2.countNonZero(mask) > 0.32 * mask.size or _shifted(a, b):
        raise ValueError(
            "지도 위치·배율 또는 배경이 달라졌습니다. 지도를 고정하고 핀만 켜서 다시 캡처해 주세요."
        )

    # Close small gaps in rings without merging the usual adjacent markers.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 7 or max(w, h) > 144 or not 0.43 <= w / h <= 1.65:
            continue
        if cv2.contourArea(contour) < 0.26 * w * h:
            continue
        dx, dy = _pin_center(marked[y : y + h, x : x + w], mask[y : y + h, x : x + w])
        result.append((x + dx, y + dy))
    result.sort(key=lambda p: (p[1], p[0]))
    return result


def _scaled_gray(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = _gray(image)
    h, w = gray.shape
    factor = min(1.0, 1280 / max(w, h))
    if factor < 1:
        gray = cv2.resize(
            gray, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=cv2.INTER_AREA
        )
    # Use both actual resize factors to account for integer rounding.
    return gray, np.array([w / gray.shape[1], h / gray.shape[0]], dtype=np.float64)


def _features(detector, gray: np.ndarray, mask: np.ndarray | None = None):
    if min(gray.shape) < 55:
        return None, None
    # Repeated white rims and labels can otherwise use up ORB's feature
    # budget. Preserve snow fields by falling back on mostly bright maps.
    white = cv2.threshold(gray, 224, 255, cv2.THRESH_BINARY)[1]
    terrain = mask
    for diameter in (19, 11):
        ui = cv2.dilate(white, np.ones((diameter, diameter), np.uint8))
        if cv2.countNonZero(ui) < 0.5 * gray.size:
            terrain = cv2.bitwise_not(ui)
            if mask is not None:
                terrain = cv2.bitwise_and(terrain, mask)
            break
    points, desc = detector.detectAndCompute(gray, terrain)
    if len(points) < 24 and terrain is not mask and cv2.countNonZero(white):
        points, desc = detector.detectAndCompute(gray, mask)
    if desc is None or len(points) < 12:
        return None, None
    return np.asarray([p.pt for p in points], dtype=np.float64), desc


def _axis_fit(src: np.ndarray, dst: np.ndarray):
    """Least squares for dst = scale * src + offset, with rotation fixed at 0."""
    mean_src, mean_dst = src.mean(0), dst.mean(0)
    centered = src - mean_src
    scale = np.sum(centered * (dst - mean_dst)) / max(np.sum(centered**2), 1e-8)
    return scale, mean_dst - scale * mean_src


class Tracker:
    """Register a north-up reference crop against a game client screenshot."""

    def __init__(self, reference: np.ndarray):
        gray, self._ref_scale = _scaled_gray(reference)
        self._orb = cv2.ORB_create(
            nfeatures=2300, scaleFactor=1.2, nlevels=10, edgeThreshold=20, fastThreshold=8
        )
        self._points, self._desc = _features(self._orb, gray)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self._previous = self._previous_shape = self._previous_result = None

    def locate(self, frame: np.ndarray) -> tuple[float, float, float, int] | None:
        """Return (scale, tx, ty, inlier_count) or None on insufficient evidence."""
        if self._desc is None:
            return None
        gray, scale = _scaled_gray(frame)
        if self._previous_shape == frame.shape and np.array_equal(gray, self._previous):
            return self._previous_result
        result = self._locate(gray, scale)
        self._previous = gray
        self._previous_shape = frame.shape
        self._previous_result = result
        return result

    def _locate(self, gray, scale):
        h, w = gray.shape
        # Do not let persistent HUD icons around the viewport determine a match.
        mask = np.zeros_like(gray)
        mask[round(0.07 * h) : round(0.92 * h), round(0.06 * w) : round(0.94 * w)] = 255
        points, desc = _features(self._orb, gray, mask)
        if desc is None:
            return None
        matches = self._matcher.knnMatch(desc, self._desc, k=2)
        # Select a single observation per reference keypoint.
        unique = {}
        for first, second in matches:
            if first.distance > 66 or first.distance >= 0.77 * second.distance:
                continue
            best = unique.get(first.trainIdx)
            if best is None or first.distance < best.distance:
                unique[first.trainIdx] = first
        if len(unique) < 12:
            return None
        src = self._points[list(unique)]
        dst = points[[m.queryIdx for m in unique.values()]]
        transform, inliers = cv2.estimateAffine2D(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=4,
            maxIters=1400,
            confidence=0.995,
            refineIters=10,
        )
        if transform is None:
            return None
        # An unrestricted fit first exposes rotation, shear and unequal zoom
        # that a forced axis fit to an unlucky narrow strip could conceal.
        linear = transform[:, :2] * scale[:, None] / self._ref_scale[None, :]
        base = np.trace(linear) / 2
        tolerance = 0.012 if inliers.sum() >= 45 else 0.025
        if base <= 0 or np.max(np.abs(linear / base - np.eye(2))) > tolerance:
            return None
        good = inliers.ravel().astype(bool)
        # Work in full-size coordinates. OpenCV maps pixel centers on resize.
        ref = (src + 0.5) * self._ref_scale - 0.5
        game = (dst + 0.5) * scale - 0.5
        for limit in (4.2, 3.5):
            if good.sum() < 12:
                return None
            zoom, offset = _axis_fit(ref[good], game[good])
            error = np.linalg.norm((zoom * ref + offset - game) / scale, axis=1)
            good = error < limit
        n = int(good.sum())
        if n < max(12, 0.26 * len(src)):
            return None

        # A minimap, text label, animal or isolated warp icon can provide many
        # corners on its own. Demand agreement across a patch of actual terrain.
        locations = dst[good].astype(np.float32)
        spread_x, spread_y = np.ptp(locations, axis=0)
        if spread_x < 0.13 * w or spread_y < 0.14 * h:
            return None
        if cv2.contourArea(cv2.convexHull(locations)) < 0.015 * w * h:
            return None
        cells = np.floor(locations / [w / 12, h / 8]).astype(int)
        if len(np.unique(cells, axis=0)) < 5:
            return None
        zoom, offset = _axis_fit(ref[good], game[good])
        if not 0.12 <= zoom <= 8:
            return None
        return float(zoom), float(offset[0]), float(offset[1]), n
