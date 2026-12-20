"""Offline integration tests. All desktop calls are mocked. No game is required."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import tempfile
import unittest
from concurrent.futures import Future
from time import monotonic
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt, QTimer
from PySide6.QtTest import QTest

import desktop
from demo import STONES, demo
from editor import Calibration, Editor
from main import Main, MatchPreview, app_setup
from model import Sheet, Store, align, combine, nearest, project
from widgets import CropDialog


class ModelTests(unittest.TestCase):
    def test_solve_and_compose(self):
        mapping = align([(10, 30), (210, 110)], [(29, 80), (329, 200)])
        np.testing.assert_allclose(mapping, (1.5, 14, 35))
        np.testing.assert_allclose(combine(mapping, (2, 4, 10, 25)), (3, 32, 80))
        for points in ([(1, 1), (3, 3)], [(329, 200), (29, 80)], [(29, 80), (302, 261)]):
            with self.assertRaises(ValueError):
                align([(10, 30), (210, 110)], points)

    def test_hit_test_excludes_collected_and_offscreen(self):
        pts = [[20, 20, True], [28, 20, False], [120, 20, False]]
        draw = list(project(pts, (1, 0, 0), 100, 80, False))
        self.assertEqual(draw, [(1, 28, 20, False)])
        self.assertEqual(nearest(draw, 27, 20, 4), 1)
        self.assertIsNone(nearest(draw, 21, 20, 4))
        self.assertIsNone(nearest([], 21, 20, 4))

    def test_store_reopen(self):
        with tempfile.TemporaryDirectory() as d:
            store = Store(d)
            arr = np.random.default_rng(33).integers(0, 255, (204, 312, 3), dtype=np.uint8)
            sheet = Sheet("지상", 2, arr, [], arr[::-1], (1.1, 7, 12), True)
            sheet.add([(100, 90), (101, 90), (40, 10)])
            store.save(sheet)
            sheet.points[1][2] = True
            store.progress(sheet)
            store.db.close()
            store = Store(d)
            got = store.read(sheet.id)
            self.assertEqual(got.points, [[100, 90, False], [40, 10, True]])
            self.assertEqual(got.mapping, sheet.mapping)
            self.assertTrue(got.calibrated)
            np.testing.assert_array_equal(got.web, arr)
            np.testing.assert_array_equal(got.base, arr[::-1])
            got.name = "지하"
            store.save(got)
            self.assertEqual(store.items(), [(sheet.id, "지하")])
            store.remove(sheet.id)
            self.assertEqual(store.items(), [])
            store.db.close()


class UITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = app_setup()
        cls.web, cls.clean, cls.game = demo()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Store(self.temp.name)
        self.sheet = Sheet("바닷가", 0, self.web)
        self.sheet.add(STONES)
        self.db.save(self.sheet)
        with patch.object(desktop, "windows", return_value=[]):
            self.main = Main(self.db)
        self.main.resize(1080, 700)
        self.main.show()
        self.app.processEvents()

    def tearDown(self):
        self.main.close()
        self.main.deleteLater()
        self.app.processEvents()
        self.temp.cleanup()

    def test_editor_mouse_detection_edit_undo(self):
        e = Editor(self.main, Sheet("임시", 1, self.web))
        e.resize(1050, 660)
        e.show()
        self.app.processEvents()
        ratio, origin = e.view.transform()
        px, py = STONES[0]
        click = QPoint(round(origin.x() + ratio * px), round(origin.y() + ratio * py))
        QTest.mouseClick(e.view, Qt.LeftButton, Qt.NoModifier, click)
        self.assertEqual(len(e.sheet.points), 14)
        QTest.mouseClick(e.view, Qt.RightButton, Qt.NoModifier, click)
        self.assertEqual(len(e.sheet.points), 13)
        e.undo()
        self.assertEqual(len(e.sheet.points), 14)
        e.undo()
        self.assertFalse(e.save.isEnabled())
        e.close()

    def test_pair_and_crop(self):
        data = np.pad(self.clean, ((20, 30), (30, 20), (0, 0)))
        e = Editor(self.main, Sheet("테스트", 3, self.web), (30, 20, 1110, 670), data.shape)
        with patch("editor.receive", return_value=data):
            e.difference(True)
        np.testing.assert_allclose([p[:2] for p in e.sheet.points], STONES, atol=1)
        np.testing.assert_array_equal(e.sheet.base, self.clean)
        c = CropDialog(e, self.clean)
        self.assertEqual(c.box, (0, 0, 1080, 650))
        e.close()

    def test_calibration_and_preview(self):
        c = Calibration(self.main, self.sheet, self.game)
        self.assertEqual(len(c.right.pins), 14)
        for (x, y, _), (a, b) in zip(c.right.pins, STONES):
            self.assertLess(np.hypot(x - 1.2 * a + 100, y - 1.2 * b + 59), 2.0)
        c.reset()
        for x, y in ((151, 182), (719, 497)):
            c.mark(c.left, x, y, False)
            c.mark(c.right, 1.2 * x - 100, 1.2 * y - 59, False)
        self.assertTrue(c.apply_btn.isEnabled())
        np.testing.assert_allclose(c.mapping, (1.2, -100, -59))
        c.mark(c.right, 0, 0, True)
        self.assertFalse(c.apply_btn.isEnabled())
        c.close()
        p = MatchPreview(self.main, self.sheet, np.zeros_like(self.game))
        self.assertEqual(p.view.pins, [])
        p.close()

    def test_record_and_switch(self):
        self.main.local_mark(*STONES[0], False)
        self.assertEqual(self.db.read(self.sheet.id).done, 1)
        self.main.local_mark(*STONES[0], True)
        self.assertEqual(self.db.read(self.sheet.id).done, 1)
        self.db.save(Sheet("지하", 1, self.clean, [[30, 30, False]]))
        self.main.load_list()
        self.assertEqual(self.main.sheet.done, 0)
        self.main.list.setCurrentIndex(1)
        self.assertEqual(self.main.sheet.done, 1)

    def test_small_game_reference_preserves_collection_access(self):
        self.sheet.reference = self.game[200:420, 100:400]
        self.sheet.calibrated = True
        self.sheet.mapping = (1.2, -200, -259)
        self.db.save(self.sheet)
        self.main.load_list()
        self.assertEqual(len(self.main.view.pins), 14)
        self.main.local_mark(*STONES[0], False)
        self.assertEqual(self.db.read(self.sheet.id).done, 1)
        e = Editor(self.main, self.sheet)
        e.clear_alignment()
        self.assertIsNone(self.sheet.reference)
        self.assertFalse(self.sheet.calibrated)
        self.assertEqual(self.sheet.mapping, (1.0, 0.0, 0.0))
        e.close()

    def test_editor_close_releases_captures(self):
        for _ in range(3):
            dialog = Editor(self.main, self.sheet)
            QTimer.singleShot(0, dialog.reject)
            self.main.run_editor(dialog)
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.assertFalse(self.main.findChildren(Editor))

    def test_late_frame_is_never_applied(self):
        w = self.main
        bounds = (0, 0, 1080, 650)
        w.live, w.paused, w.rect = True, False, bounds
        w.next = monotonic() + 5
        w.target = (123, 999)
        w.sent_at = monotonic() - 1
        w.submitted = w.epoch
        w.future = Future()
        w.future.set_result((1, 0, 0, 90))
        with patch.object(desktop, "active_rect", return_value=bounds):
            w.tick()
        self.assertIsNone(w.result)
        self.assertFalse(w.overlay.isVisible())
        w.live = False

    def test_frame_then_focus_lost_then_stale_result(self):
        w = self.main
        bounds = (-1300, 40, 1080, 650)
        w.live, w.paused, w.rect = True, False, bounds
        w.next = monotonic() + 5
        w.target = (123, 999)
        w.sent_at = monotonic()
        w.submitted = w.epoch
        w.future = Future()
        w.future.set_result((1, 0, 0, 90))
        with (
            patch.object(desktop, "active_rect", return_value=bounds),
            patch.object(desktop, "place", return_value=True),
        ):
            w.tick()
            self.assertTrue(w.overlay.isVisible())
            self.assertTrue(w.overlay.windowFlags() & Qt.WindowTransparentForInput)
            x, y = STONES[0]
            with patch.object(desktop, "cursor", return_value=(x - 1300, y + 40)):
                w.hotkey(2)
            self.assertEqual(w.sheet.done, 1)
            self.assertEqual(len(w.overlay.items), 13)
            w.hotkey(3)
            self.assertEqual(len(w.overlay.items), 14)
        w.sent_at = monotonic()
        w.submitted = w.epoch
        w.future = Future()
        with patch.object(desktop, "active_rect", return_value=None):
            w.tick()
        self.assertFalse(w.overlay.isVisible())
        w.future.set_result((1, 0, 0, 90))
        with patch.object(desktop, "active_rect", return_value=bounds):
            w.tick()
            self.assertFalse(w.overlay.isVisible())
            w.hotkey(1)
            self.assertTrue(w.paused)
        w.live = False


if __name__ == "__main__":
    unittest.main()
