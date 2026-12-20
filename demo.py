"""Deterministic, original map for the offline registration and pin tutorial."""

import cv2
import numpy as np

# All stones are inside the smaller, zoomed game viewport.
STONES = (
    (407, 104),
    (668, 130),
    (850, 155),
    (244, 187),
    (518, 217),
    (735, 270),
    (329, 301),
    (921, 332),
    (562, 369),
    (182, 402),
    (673, 452),
    (396, 470),
    (816, 502),
    (487, 537),
)
_AA = cv2.LINE_AA


def _terrain(rng):
    """Shape a bay and inland lake, then warp the coastline at multiple scales."""
    w, h = 1080, 650
    y, x = np.indices((h, w), np.float32)

    def noise(scale):
        lattice = rng.uniform(-1, 1, (h // scale + 2, w // scale + 2))
        return cv2.resize(lattice.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)

    mask = np.zeros((h, w), np.uint8)
    for cx, cy, rx, ry, rotation in [
        (425, 320, 227, 195, 30),
        (495, 200, 181, 147, -35),
        (630, 208, 193, 111, 12),
        (655, 119, 112, 75, 21),
        (375, 169, 92, 86, 0),
        (261, 212, 84, 81, 0),
        (421, 463, 179, 91, 21),
        (606, 438, 173, 91, 13),
        (666, 338, 94, 136, 16),
        (817, 440, 81, 141, -17),
        (902, 382, 140, 71, -40),
        (827, 203, 114, 78, -35),
        (941, 194, 56, 24, 23),
        (172, 400, 92, 61, -55),
        (95, 305, 50, 30, -10),
        (130, 223, 17, 26, 30),
        (255, 512, 37, 26, -19),
        (295, 547, 17, 12, 0),
        (635, 580, 40, 21, 20),
        (682, 599, 17, 12, -5),
        (970, 513, 32, 20, -35),
        (1031, 237, 26, 21, 0),
    ]:
        cv2.ellipse(mask, (cx, cy), (rx, ry), rotation, 0, 360, 1, -1)
    cv2.ellipse(mask, (445, 264), (81, 61), -23, 0, 360, 0, -1)
    cv2.ellipse(mask, (406, 297), (48, 54), 0, 0, 360, 0, -1)
    cv2.ellipse(mask, (445, 270), (24, 15), -35, 0, 360, 1, -1)

    def warp():
        return sum(noise(s) * a for s, a in [(57, 18), (20, 10), (8, 5), (3, 2)])

    mask = cv2.remap(mask, x + warp(), y + warp(), cv2.INTER_NEAREST)
    shore = cv2.distanceTransform(mask, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    shore = cv2.GaussianBlur(shore, (0, 0), 1.3)
    relief = 0.66 * shore + noise(65) * 9 + noise(23) * 5 + noise(7) * 1.6
    # Color shelves give the deep water a different profile from the uplands.
    levels = [-150, -75, -32, -15, -8, -4, -2, 0, 1, 4, 5, 10, 18, 28, 41, 70]
    palette = [
        (43, 97, 138),
        (53, 126, 162),
        (57, 152, 175),
        (84, 183, 188),
        (121, 208, 199),
        (152, 223, 204),
        (131, 211, 196),
        (245, 248, 216),
        (201, 159, 107),
        (249, 221, 163),
        (245, 219, 163),
        (193, 205, 126),
        (158, 192, 109),
        (130, 174, 106),
        (92, 152, 108),
        (87, 137, 108),
    ]
    height = np.where(shore > 6, 6 + np.maximum(0, relief), shore)
    field = np.stack([np.interp(height, levels, channel) for channel in zip(*palette)], axis=2)
    hill = cv2.GaussianBlur(relief, (0, 0), 2.5)
    dy, dx = np.gradient(hill)
    tint = np.where(
        shore > 6, 10 * (dx + dy) - 15 * (hill % 12 < 1), 4 * noise(42) + 23 * (np.abs(shore + 12) < 0.6)
    )
    tint += rng.normal(0, 2, shore.shape) + noise(15) * 3
    rgb = (field + tint[:, :, None]).clip(0, 255).astype(np.uint8)
    # Short broken wave crests and a few glints.
    for _ in range(950):
        i, j = rng.integers((0, 0), (w, h))
        if shore[j, i] < -8:
            ink = tuple(int(c) for c in np.minimum(255, rgb[j, i].astype(int) + 35))
            cv2.ellipse(rgb, (i, j), (int(rng.integers(3, 10)), 1), -2, 5, 165, ink, 1, _AA)
    return rgb, shore


def _road(image, controls, outer, inner, width):
    """Approximate a smooth path with interpolated cubic segments."""
    controls = np.float32(controls)
    path = cv2.resize(controls[None, ...], (len(controls) * 12, 1), interpolation=cv2.INTER_CUBIC)
    path = [path.round().astype(np.int32).reshape(-1, 2)]
    for color, size in ((outer, width + 2), (inner, width)):
        cv2.polylines(image, path, False, color, size, _AA)


def _trees(image, shore, rng):
    trees = []
    for x, y, size in [
        (267, 198, 43),
        (347, 162, 27),
        (282, 287, 48),
        (167, 408, 35),
        (339, 345, 28),
        (350, 472, 42),
        (475, 515, 25),
        (627, 402, 37),
        (661, 243, 51),
        (744, 178, 33),
        (862, 174, 41),
        (834, 489, 48),
        (919, 365, 41),
        (505, 173, 23),
        (635, 107, 33),
        (521, 333, 34),
    ]:
        for px, py in rng.normal((x, y), size * 0.63, (size * 3, 2)).round().astype(int):
            if 0 <= px < image.shape[1] and 0 <= py < image.shape[0] and shore[py, px] > 7:
                trees.append((int(py), int(px), int(rng.integers(3, 7))))
    for y, x, r in sorted(trees):
        hue = int(rng.integers(-10, 14))
        cv2.ellipse(image, (x + 1, y + 2), (r, r - 1), 0, 0, 360, (70, 128, 95), -1, _AA)
        cv2.circle(image, (x, y), r, (59 + hue, 127 + hue, 87), -1, _AA)
        cv2.circle(image, (x - 1, y - 1), r - 1, (99 + hue, 165 + hue, 94), -1, _AA)
        cv2.ellipse(
            image, (x - 1, y - 1), (r - 2, r - 2), 0, 147, 272, (150 + hue, 190 + hue, 100), 1, _AA
        )


def _peaks(image, x, y, size):
    """Draw a compact massif with shaded faces, snow line and ochre ridges."""
    for i, j, r in [(-27, 4, 34), (19, -4, 35), (0, -2, 51), (-37, 14, 20), (29, 12, 27), (-9, 15, 33)]:

        def facet(color, points, r=r, i=i, j=j):
            polygon = ((np.float32(points) * r + (i, j)) * size + (x, y)).round()
            cv2.fillPoly(image, [polygon.astype(np.int32)], color, _AA)

        facet((91, 107, 94), [(-0.9, 0.12), (-0.51, -0.3), (0, -1), (0.38, -0.45), (0.78, 0.06)])
        facet(
            (189, 180, 135),
            [
                (-0.84, 0.06),
                (-0.48, -0.28),
                (0, -0.98),
                (0.13, -0.25),
                (0.02, -0.31),
                (0.14, 0.03),
                (-0.23, -0.1),
            ],
        )
        facet((136, 141, 116), [(0.1, -0.69), (0.4, -0.28), (0.57, 0.02), (0.37, -0.14), (0.1, 0.03)])
        facet((224, 207, 154), [(-0.45, -0.18), (-0.1, -0.74), (-0.14, -0.44)])
        facet(
            (250, 239, 206),
            [
                (-0.38, -0.48),
                (0, -1),
                (0.34, -0.5),
                (0.08, -0.61),
                (0.04, -0.45),
                (-0.07, -0.69),
                (-0.24, -0.55),
            ],
        )
        facet((184, 206, 192), [(0, -1), (0.34, -0.5), (0.08, -0.61), (0.04, -0.45)])


def _town(image, x, y, size, rng):
    """Stone bastions and terracotta roofs seen from above."""
    for radius, color in [
        (size + 3, (101, 122, 102)),
        (size + 1, (245, 218, 172)),
        (size - 3, (156, 132, 105)),
        (size - 5, (222, 190, 133)),
    ]:
        cv2.circle(image, (x, y), radius, color, -1, _AA)
    for index in range(8):
        angle = np.pi * index / 4
        a, b = round(size * np.cos(angle)), round(size * np.sin(angle))
        cv2.line(image, (x, y), (x + a, y + b), (249, 225, 179), 3, _AA)
        cv2.circle(image, (x + a, y + b), 4, (124, 103, 91), -1, _AA)
        cv2.circle(image, (x + a, y + b), 3, (245, 222, 192), -1, _AA)
    for radius in range(13, size - 6, 9):
        count = round(radius * np.pi / 5)
        for angle in (np.arange(count) + 0.5) * 2 * np.pi / count:
            if abs(np.sin(4 * angle)) < 0.23:
                continue
            center = (x + radius * np.cos(angle), y + radius * np.sin(angle))
            roof = cv2.boxPoints((center, (6, float(rng.integers(6, 10))), np.degrees(angle)))
            corners = np.int32(roof.round())
            cv2.fillPoly(image, [corners + (1, 2)], (139, 111, 88), _AA)
            cv2.fillPoly(image, [corners], (196, 97, 67), _AA)
            cv2.line(image, tuple(corners[0]), tuple(corners[1]), (251, 164, 96), 2, _AA)
    for radius, color in [(10, (247, 225, 180)), (8, (170, 90, 64)), (5, (253, 180, 100))]:
        cv2.circle(image, (x, y), radius, color, -1, _AA)


def _bridge(image, x, y, angle):
    along = np.array([np.cos(angle), np.sin(angle)])
    across = np.array([-along[1], along[0]])

    def point(u, v):
        return tuple(np.int32(((x, y) + u * along + v * across).round()))

    cv2.line(image, point(-10, 0), point(10, 0), (127, 94, 76), 8, _AA)
    for i in range(-12, 13, 3):
        cv2.line(image, point(i, -4), point(i, 4), (233, 179, 117), 1, _AA)
    for j in (-5, 5):
        cv2.line(image, point(-12, j), point(12, j), (108, 85, 76), 2, _AA)
        cv2.line(image, point(-12, j - 1), point(12, j - 1), (253, 215, 157), 1, _AA)


def _compass(image):
    center = np.array([94, 549])
    for radius in (26, 35, 38):
        cv2.circle(image, tuple(center), radius, (151, 200, 201), 1, _AA)
    for i in range(8):
        t = i * np.pi / 4
        axis = np.array([np.sin(t), -np.cos(t)])
        cross = np.array([np.cos(t), np.sin(t)])
        tip = center + (30 if i % 2 else 49 if i else 58) * axis
        for sign, color in [(-1, (245, 221, 161)), (1, (76, 130, 149))]:
            side = center + 9 * axis + 7 * sign * cross
            facet = np.int32([center, side.round(), tip.round()])
            cv2.fillPoly(image, [facet], color, _AA)
            cv2.polylines(image, [facet], True, (248, 227, 175), 1, _AA)
    for radius, color in [(7, (250, 230, 173)), (5, (48, 108, 142)), (2, (238, 203, 126))]:
        cv2.circle(image, tuple(center), radius, color, -1, _AA)


def _stone(image, x, y):
    cv2.circle(image, (x, y + 1), 18, (42, 69, 82), -1, _AA)
    cv2.circle(image, (x, y), 17, (255, 255, 255), -1, _AA)
    cv2.circle(image, (x, y), 14, (37, 47, 75), -1, _AA)
    for color, polygon in [
        ((220, 252, 253), [(0, -10), (-7, -2), (-3, -2)]),
        ((56, 185, 205), [(-7, -2), (-3, -2), (0, 10)]),
        ((81, 227, 208), [(0, -10), (-3, -2), (3, -2)]),
        ((203, 254, 240), [(-3, -2), (3, -2), (0, 10)]),
        ((52, 153, 194), [(0, -10), (7, -2), (3, -2)]),
        ((32, 139, 177), [(7, -2), (3, -2), (0, 10)]),
    ]:
        cv2.fillPoly(image, [np.int32(polygon) + (x, y)], color, _AA)


def demo() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return RGB web, clean and game maps without disk, network or screen access."""
    rng = np.random.default_rng(425)
    clean, shore = _terrain(rng)
    _trees(clean, shore, rng)
    for x, y, size in [
        (427, 150, 1.2),
        (488, 118, 0.75),
        (471, 161, 0.74),
        (588, 226, 0.81),
        (353, 388, 1.0),
        (405, 416, 0.72),
        (705, 193, 0.78),
        (854, 416, 0.9),
        (897, 391, 0.63),
        (741, 362, 0.81),
        (691, 343, 0.64),
    ]:
        _peaks(clean, x, y, size)
    water = clean[shore < -2].copy()
    _road(
        clean,
        [(455, 327), (466, 340), (474, 365), (509, 404), (533, 460), (588, 471), (610, 518)],
        (192, 212, 153),
        (80, 175, 192),
        7,
    )
    clean[shore < -2] = water
    trails = [
        [
            (301, 237),
            (357, 220),
            (404, 191),
            (447, 174),
            (488, 174),
            (545, 152),
            (612, 176),
            (654, 160),
            (720, 147),
            (796, 190),
            (837, 222),
        ],
        [
            (301, 237),
            (289, 307),
            (289, 394),
            (366, 435),
            (454, 465),
            (501, 438),
            (568, 428),
            (607, 364),
            (646, 332),
            (667, 280),
            (727, 269),
        ],
        [
            (454, 465),
            (451, 396),
            (438, 357),
            (492, 351),
            (562, 307),
            (604, 313),
            (607, 364),
            (683, 393),
            (746, 437),
            (799, 450),
            (857, 468),
        ],
        [(545, 152), (540, 217), (560, 262), (562, 307)],
        [(857, 468), (911, 431), (947, 379), (965, 337)],
    ]
    for trail in trails:
        _road(clean, trail, (173, 149, 101), (247, 213, 145), 3)
    _bridge(clean, 468, 354, -0.06)
    _bridge(clean, 521, 434, -0.14)
    for x, y, size in [
        (301, 237, 25),
        (545, 152, 21),
        (454, 465, 19),
        (607, 364, 43),
        (837, 222, 18),
        (857, 468, 23),
    ]:
        _town(clean, x, y, size, rng)
    game = cv2.warpAffine(
        clean,
        np.float32([[1.2, 0, -100], [0, 1.2, -59]]),
        (clean.shape[1], clean.shape[0]),
        flags=cv2.INTER_CUBIC,
    )
    # An interface element stays fixed even as the game camera moves.
    _compass(clean)
    _compass(game)
    web = clean.copy()
    for x, y in STONES:
        _stone(web, x, y)
    return web, clean, game
