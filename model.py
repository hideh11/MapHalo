"""Local map sheets. Coordinates stay in the cropped web map even after calibration."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from math import hypot
from pathlib import Path

import cv2
import numpy as np

KINDS = ("눈동자", "보물상자", "채집물", "기타")
COLORS = ("#5DE8D4", "#FFCA65", "#A4ED7E", "#DBAEFF")


def align(web, game):
    """Fit north-up scale and translation. Reject swapped or rotated anchors."""
    if len(web) != 2 or len(game) != 2:
        raise ValueError("두 지도에서 같은 지점 두 곳을 순서대로 선택하세요.")
    a, b = np.array(web, dtype=float), np.array(game, dtype=float)
    u, v = a[1] - a[0], b[1] - b[0]
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 100:
        raise ValueError("서로 더 멀리 떨어진 두 지점을 선택하세요.")
    scale = float(u @ v / (u @ u))
    if not 0.1 < scale < 10 or np.linalg.norm(v - scale * u) > max(6, 0.018 * np.linalg.norm(v)):
        raise ValueError("지점의 방향이 일치하지 않습니다. 같은 순서로 정확한 중심을 선택하세요.")
    tx, ty = b.mean(0) - scale * a.mean(0)
    return scale, float(tx), float(ty)


def combine(mapping, match):
    a, x, y = mapping
    b, dx, dy = match[:3]
    return a * b, x * b + dx, y * b + dy


def project(points, mapping, w, h, show_done=True):
    s, tx, ty = mapping
    for i, (x, y, done) in enumerate(points):
        px, py = x * s + tx, y * s + ty
        if (show_done or not done) and 0 <= px < w and 0 <= py < h:
            yield i, px, py, done


def nearest(items, x, y, radius):
    dist, idx = min(((hypot(x - px, y - py), i) for i, px, py, _ in items), default=(float("inf"), None))
    return idx if dist <= radius else None


def encode(rgb):
    if rgb is None:
        return None
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("지도 저장 실패")
    return buf.tobytes()


def decode(data):
    if data is None:
        return None
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError("손상된 지도 이미지입니다.")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


@dataclass
class Sheet:
    name: str
    kind: int
    web: np.ndarray
    points: list = field(default_factory=list)
    reference: np.ndarray | None = None
    mapping: tuple = (1.0, 0.0, 0.0)
    calibrated: bool = False
    id: int | None = None

    @property
    def base(self):
        return self.web if self.reference is None else self.reference

    @property
    def done(self):
        return sum(bool(p[2]) for p in self.points)

    def add(self, xy, distance=5):
        for x, y in xy:
            if any(hypot(x - px, y - py) < distance for px, py, _ in self.points):
                continue
            self.points.append([float(x), float(y), False])


class Store:
    def __init__(self, folder):
        folder = Path(folder)
        folder.mkdir(exist_ok=True, parents=True)
        self.db = sqlite3.connect(folder / "sheets.sqlite3")
        self.db.execute("""CREATE TABLE IF NOT EXISTS sheets(
                id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, kind INTEGER,
                web BLOB, reference BLOB, mapping TEXT, calibrated INTEGER, points TEXT)""")

    def items(self):
        return list(self.db.execute("SELECT id,name FROM sheets ORDER BY id DESC"))

    def read(self, key):
        row = self.db.execute(
            "SELECT name,kind,web,points,reference,mapping,calibrated FROM sheets WHERE id=?", (key,)
        ).fetchone()
        if row is None:
            raise ValueError("저장한 지도를 찾을 수 없습니다.")
        name, kind, image, points, ref, mapping, cal = row
        return Sheet(
            name,
            kind,
            decode(image),
            json.loads(points),
            decode(ref),
            tuple(json.loads(mapping)),
            bool(cal),
            key,
        )

    def save(self, sheet):
        args = (
            sheet.name,
            sheet.kind,
            encode(sheet.web),
            encode(sheet.reference),
            json.dumps(sheet.mapping),
            int(sheet.calibrated),
            json.dumps(sheet.points),
        )
        with self.db:
            if sheet.id is None:
                key = self.db.execute("INSERT INTO sheets VALUES(NULL,?,?,?,?,?,?,?)", args).lastrowid
            else:
                key = sheet.id
                self.db.execute(
                    "UPDATE sheets SET name=?,kind=?,web=?,reference=?,mapping=?,calibrated=?,points=? WHERE id=?",
                    args + (key,),
                )
        sheet.id = key

    def progress(self, sheet):
        with self.db:
            cursor = self.db.execute(
                "UPDATE sheets SET points=? WHERE id=?", (json.dumps(sheet.points), sheet.id)
            )
            if not cursor.rowcount:
                raise ValueError("지도가 삭제되었습니다.")

    def remove(self, key):
        with self.db:
            self.db.execute("DELETE FROM sheets WHERE id=?", (key,))
