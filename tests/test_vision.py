"""Procedural map scenes only. No proprietary map or game assets."""

import unittest

import cv2
import numpy as np

from vision import Tracker, detect_pins


def terrain(seed=37, width=960, height=600):
    rng = np.random.default_rng(seed)
    field = np.zeros((height, width), np.float32)
    for period, amplitude in ((172, 1.0), (69, 0.4), (25, 0.23), (11, 0.12)):
        noise = rng.normal(size=(height // period + 2, width // period + 2))
        field += cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC) * amplitude
    palette = np.uint8(
        [
            [47, 118, 148],
            [77, 155, 171],
            [209, 194, 145],
            [140, 174, 103],
            [114, 159, 87],
            [85, 132, 80],
            [122, 142, 100],
            [168, 151, 112],
        ]
    )
    indices = np.digitize(field, [-0.9, -0.58, -0.45, -0.05, 0.25, 0.63, 1.2])
    image = palette[indices]
    for _ in range(27):
        x, y = int(rng.integers(width)), int(rng.integers(height))
        cv2.circle(image, (x, y), 7, (241, 243, 213), 2, cv2.LINE_AA)
    return cv2.GaussianBlur(image, (3, 3), 0.6)


def project(image, zoom, tx, ty, size=(1280, 720)):
    return cv2.warpAffine(
        image, np.float64([[zoom, 0, tx], [0, zoom, ty]]), size, borderValue=(45, 117, 160)
    )


class MarkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean = terrain()

    def test_find_solid_ring_and_teardrop(self):
        marked = self.clean.copy()
        cv2.circle(marked, (440, 112), 14, (222, 11, 22), -1, cv2.LINE_AA)
        cv2.circle(marked, (370, 260), 12, (12, 22, 254), 3, cv2.LINE_AA)
        cv2.circle(marked, (103, 385), 11, (252, 243, 251), -1)
        cv2.fillConvexPoly(marked, np.int32([[94, 390], [112, 390], [103, 406]]), (252, 243, 251))
        cv2.rectangle(marked, (3, 44), (143, 59), (0, 0, 0), -1)
        marked[31, 75] = 255
        pins = detect_pins(self.clean, marked)
        self.assertEqual(len(pins), 3)
        np.testing.assert_allclose(pins, [(440, 112), (370, 260), (103, 390)], atol=1.0)

    def test_no_change(self):
        self.assertEqual(detect_pins(self.clean, self.clean), [])

    def test_round_markers_with_underground_badges(self):
        marked = self.clean.copy()
        expected = []
        for i, radius in enumerate(range(13, 18)):
            x, y = 75 + i * 147, 89 + i * 72
            patch = marked[y - 23 : y + 23, x - 23 : x + 23]
            overlay = patch.copy()
            cv2.circle(overlay, (23, 23), radius, (154, 185, 229), -1, cv2.LINE_AA)
            patch[:] = cv2.addWeighted(overlay, 0.35, patch, 0.65, 0)
            cv2.circle(marked, (x, y), radius, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.circle(marked, (x, y), 8, (148, 42, 83), -1, cv2.LINE_AA)
            cv2.circle(marked, (x + 13, y + 13), 6, (14, 14, 14), -1, cv2.LINE_AA)
            expected.append((x, y))
        np.testing.assert_allclose(detect_pins(self.clean, marked), expected, atol=1.0)

    def test_reject_misaligned_or_resized_images(self):
        for wrong in [
            self.clean[:-1],
            np.roll(self.clean, 2, axis=1),
            np.roll(self.clean, 140, axis=0),
            project(self.clean, 1.02, -10, -6, (960, 600)),
            terrain(32),
        ]:
            with self.assertRaises(ValueError):
                detect_pins(self.clean, wrong)
        sparse = np.full_like(self.clean, 131)
        for x, y in np.random.default_rng(41).integers((30, 30), (930, 570), size=(20, 2)):
            cv2.circle(sparse, (x, y), 12, (255, 255, 255), 3, cv2.LINE_AA)
        with self.assertRaises(ValueError):
            detect_pins(sparse, np.roll(sparse, 135, axis=1))


class TrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = terrain()

    def check_projection(self, transform, expected, tolerance):
        self.assertIsNotNone(transform)
        zoom, tx, ty, n = transform
        self.assertGreaterEqual(n, 12)
        points = np.float64([[132, 91], [520, 255], [806, 500]])
        np.testing.assert_allclose(
            points * zoom + [tx, ty], points * expected[0] + expected[1:], atol=tolerance
        )

    def test_pan_and_zoom_with_partial_cover_and_exposure(self):
        tracker = Tracker(self.ref)
        for transform in [(1.0, 235, 34), (0.7, 131, 196), (1.45, -223, -95), (2.0, -150, -384)]:
            with self.subTest(transform=transform):
                shot = project(self.ref, *transform)
                shot = cv2.convertScaleAbs(shot, alpha=0.78, beta=14)
                cv2.rectangle(shot, (811, 190), (1279, 440), (29, 25, 38), -1)
                self.check_projection(tracker.locate(shot), transform, 3.0)

    def test_4k_and_cache(self):
        transform = (3.4, 277, 78)
        shot = project(self.ref, *transform, size=(3840, 2160))
        tracker = Tracker(self.ref)
        first = tracker.locate(shot)
        self.check_projection(first, transform, 4.5)
        self.assertEqual(first, tracker.locate(shot.copy()))
        self.assertIsNone(tracker.locate(np.zeros_like(shot)))

    def test_dense_markers_and_different_game_labels(self):
        marked = self.ref.copy()
        game = self.ref.copy()
        rng = np.random.default_rng(41)
        for x, y in rng.integers((30, 30), (930, 570), size=(70, 2)):
            cv2.circle(marked, (x, y), 15, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.circle(marked, (x, y), 8, (140, 27, 89), -1, cv2.LINE_AA)
            cv2.circle(marked, (x + 13, y + 13), 6, (18, 18, 18), -1, cv2.LINE_AA)
        for x, y in rng.integers((30, 30), (930, 570), size=(19, 2)):
            cv2.putText(
                game, "Place", (x, y), cv2.FONT_HERSHEY_PLAIN, 1.2, (244, 240, 230), 1, cv2.LINE_AA
            )
        transform = (1.45, -200, -100)
        self.check_projection(Tracker(marked).locate(project(game, *transform)), transform, 3.0)

    def test_unrelated_image_rotation_minimap_and_textureless(self):
        tracker = Tracker(self.ref)
        self.assertIsNone(Tracker(np.zeros_like(self.ref)).locate(self.ref))
        self.assertIsNone(tracker.locate(terrain(88)))
        rotated = cv2.warpAffine(self.ref, cv2.getRotationMatrix2D((480, 300), 7, 1.0), (960, 600))
        self.assertIsNone(tracker.locate(rotated))
        stretched = cv2.resize(self.ref, (1010, 600))
        self.assertIsNone(tracker.locate(stretched))
        sheared = cv2.warpAffine(self.ref, np.float64([[1, 0.05, 0], [0, 1, 0]]), (960, 600))
        self.assertIsNone(tracker.locate(sheared))
        tiny = terrain(45)
        tiny[:120, :140] = self.ref[70:190, 160:300]
        self.assertIsNone(tracker.locate(tiny))


if __name__ == "__main__":
    unittest.main()
