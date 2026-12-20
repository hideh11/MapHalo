"""Single-capture matching on original, procedurally drawn map symbols."""

import unittest

import cv2
import numpy as np

from similar import similar_pins


def scene(radius, badge=False):
    rng = np.random.default_rng(712)
    bg = rng.integers(35, 225, (14, 20, 3), dtype=np.uint8)
    image = cv2.resize(bg, (720, 480), interpolation=cv2.INTER_CUBIC)
    cv2.line(image, (0, 310), (690, 120), (240, 240, 219), 5, cv2.LINE_AA)
    cv2.putText(
        image, "North", (200, 410), cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA
    )

    def pin(center, kind="leaf", underground=False):
        x, y = center
        patch = image[y - radius : y + radius + 1, x - radius : x + radius + 1]
        inside = cv2.circle(np.zeros(patch.shape[:2], np.uint8), (radius, radius), radius, 1, -1).astype(
            bool
        )
        patch[inside] = patch[inside] * 0.26 + np.array([19, 34, 57])
        cv2.circle(image, center, radius, (255, 255, 255), max(2, round(radius * 0.19)), cv2.LINE_AA)
        if kind in ("leaf", "other color"):
            color = (255, 165, 67) if kind == "leaf" else (59, 175, 248)
            cv2.ellipse(
                image,
                center,
                (round(0.58 * radius), round(0.32 * radius)),
                -42,
                0,
                360,
                color,
                -1,
                cv2.LINE_AA,
            )
        elif kind == "other shape":
            cv2.line(
                image,
                (x - radius // 2, y - radius // 2),
                (x + radius // 2, y + radius // 2),
                (255, 165, 67),
                radius // 2,
                cv2.LINE_AA,
            )
        if underground:
            p = (x + round(radius * 0.72), y + round(radius * 0.72))
            cv2.circle(image, p, round(radius * 0.43), (10, 13, 20), -1, cv2.LINE_AA)
            cv2.circle(image, p, round(radius * 0.12), (245, 245, 245), -1, cv2.LINE_AA)

    expected = [(95, 75), (340, 176), (590, 365)]
    pin(expected[0], underground=badge)
    pin(expected[1], underground=not badge)
    pin(expected[2])
    pin((235, 280), "other shape")
    pin((607, 130), "other color")
    pin((460, 340), "empty")
    return image, expected


class SimilarTests(unittest.TestCase):
    def test_scale_badge_offset_and_distractors(self):
        for radius in (11, 15, 17, 24, 36, 40):
            for badge in (False, True):
                with self.subTest(radius=radius, badge=badge):
                    image, expected = scene(radius, badge)
                    copy = image.copy()
                    found = similar_pins(image, 95 + radius // 3, 75 - radius // 4)
                    np.testing.assert_allclose(found, expected, atol=1.0)
                    np.testing.assert_array_equal(image, copy)

    def test_single_pin(self):
        image, _ = scene(16)
        found = similar_pins(image, 606.6, 131.5)
        np.testing.assert_allclose(found, [(607, 130)], atol=1.0)

    def test_thin_outline_on_large_icons(self):
        image = np.full((250, 380, 3), 72, np.uint8)
        expected = [(95, 72), (256, 156)]
        for p in expected:
            cv2.circle(image, p, 40, (255, 255, 255), -1)
            cv2.circle(image, p, 37, (30, 34, 57), -1)
            cv2.circle(image, p, 20, (240, 80, 25), -1)
        np.testing.assert_allclose(similar_pins(image, 102, 68), expected, atol=1.0)

    def test_invalid_selection(self):
        blank = np.zeros((140, 222, 3), np.uint8)
        for image, x, y in ((blank, 40, 42), (blank, -1, 50), (blank, 0, 140), (blank[:, :, 0], 33, 32)):
            with self.assertRaises(ValueError):
                similar_pins(image, x, y)


if __name__ == "__main__":
    unittest.main()
