"""MapHalo for Windows. Launch with Start.bat."""

from __future__ import annotations

import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import cv2
from PySide6.QtCore import QLockFile, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QMessageBox,
    QProgressBar,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import desktop
from editor import Editor, get_cropped, pick_source
from model import KINDS, Sheet, Store, combine, nearest, project
from vision import Tracker, detect_pins
from widgets import (
    STYLE,
    MapView,
    Overlay,
    app_icon,
    button,
    fit_dialog,
    label,
    receive,
    row,
    warn,
)

URL = "https://gamedot.org/genshin/map/teyvat"


def locate(target, rect, tracker):
    image = desktop.grab(target, rect)
    if image is None:
        return None
    return tracker.locate(image)


class MatchPreview(QDialog):
    def __init__(self, parent, sheet, frame):
        super().__init__(parent)
        self.setWindowTitle("인식 확인")
        layout = QVBoxLayout(self)
        self.view = MapView()
        self.view.image(frame)
        self.view.kind = sheet.kind
        hit = Tracker(sheet.base).locate(frame)
        if hit:
            h, w = frame.shape[:2]
            mappings = project(sheet.points, combine(sheet.mapping, hit), w, h)
            self.view.pins = [(x, y, d) for _, x, y, d in mappings]
            msg = f"게임 화면 안에 핀 {len(self.view.pins)}개  ·  지형 특징점 {hit[3]}개 일치"
            help_text = "핀 위치를 비교해 보세요. 어긋난다면 편집에서 게임 지도 보정을 사용하세요."
        else:
            msg = "지도 위치를 인식하지 못했습니다"
            help_text = "같은 지역과 층, 비슷한 배율의 캡처로 재시도하세요. 계속 실패하면 편집에서 게임 지도를 보정하세요."
        layout.addWidget(label(msg, "big"))
        layout.addWidget(label(help_text, "sub", True))
        layout.addWidget(self.view, 1)
        layout.addLayout(
            row(
                label("휠로 확대하거나 드래그해 이동할 수 있습니다.", "sub"),
                None,
                button("닫기", self.accept, "action"),
            )
        )
        fit_dialog(self)


class Main(QWidget):
    def __init__(self, store):
        super().__init__()
        self.store = store
        self.sheet = self.target = self.tracker = None
        self.live = self.paused = False
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.next = self.last_match = 0.0
        self.result = self.rect = None
        self.epoch = 0
        self.overlay = Overlay()
        self.setWindowTitle("MapHalo  ·  원신 수집 지도")
        self.setMinimumSize(845, 540)
        self.design()
        self.refresh_windows()
        self.load_list()
        self.shortcut = QShortcut(QKeySequence.Paste, self)
        self.shortcut.activated.connect(lambda: self.create_sheet(True))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.setInterval(40)
        fit_dialog(self, 1120, 745)

    def design(self):
        frame = QVBoxLayout(self)
        frame.setContentsMargins(24, 18, 24, 18)
        frame.setSpacing(14)
        self.sample = button("예시로 체험", self.demo)
        frame.addLayout(
            row(
                label("MapHalo", "brand"),
                label("    원신 수집 지도", "subtitle"),
                None,
                button("원신 맵스 열기 ↗", lambda: QDesktopServices.openUrl(QUrl(URL)), "link"),
                self.sample,
            )
        )
        body = QHBoxLayout()
        body.setSpacing(20)
        frame.addLayout(body, 1)
        left = QVBoxLayout()
        left.setSpacing(10)
        body.addLayout(left, 1)
        self.list = QComboBox()
        self.list.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.list.currentIndexChanged.connect(self.select)
        self.edit_btn = button("편집 · 보정", self.edit)
        self.delete_btn = button("삭제", self.remove, "danger")
        title = row(self.list, self.edit_btn, self.delete_btn)
        title.setStretch(0, 1)
        left.addLayout(title)
        self.view = MapView(
            "원신 맵스에서 수집물 핀이 보이는 화면을 복사한 뒤\nCtrl + V 를 누르세요.\n\n먼저 ‘예시로 체험’을 눌러 보셔도 됩니다."
        )
        self.view.clicked.connect(self.local_mark)
        left.addWidget(self.view, 1)
        self.kind = label("지역을 등록하세요", "section")
        self.stat = label("0 / 0", "stat")
        self.restore = button("수집 초기화", self.reset_checks, "link")
        left.addLayout(row(self.kind, None, self.stat, self.restore))
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1)
        left.addWidget(self.progress)
        left.addWidget(
            label("지도에서 클릭해 수집 체크    ·    휠로 확대    ·    드래그해 이동", "sub", True)
        )
        aside = QFrame()
        aside.setObjectName("panel")
        aside.setFixedWidth(312)
        body.addWidget(aside)
        side = QVBoxLayout(aside)
        side.setContentsMargins(17, 16, 17, 16)
        side.setSpacing(8)
        side.addWidget(label("01    지도 가져오기", "section"))
        self.paste = button("핀 있는 화면 붙여넣기", lambda: self.create_sheet(True))
        self.file = button("파일", lambda: self.create_sheet(False))
        side.addLayout(row(self.paste, self.file))
        side.addWidget(
            label("맵스에서 지역과 층을 고른 뒤 핀을 켜고 Alt + PrtSc로 창을 복사하세요.", "sub", True)
        )
        self.preview = button("게임 캡처로 인식 확인", lambda: None)
        self.preview.setMenu(pick_source(self, self.preview_frame))
        side.addWidget(self.preview)
        side.addSpacing(3)
        side.addWidget(label("02    대상 창", "section"))
        self.targets = QComboBox()
        self.targets.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.targets.setMinimumContentsLength(9)
        self.refresh_btn = button("새로고침", self.refresh_windows)
        select = row(self.targets, self.refresh_btn)
        select.setStretch(0, 1)
        side.addLayout(select)
        self.done_check = QCheckBox("완료 핀 표시")
        self.done_check.toggled.connect(self.settings)
        self.pin_radius = QSpinBox()
        self.pin_radius.setButtonSymbols(QSpinBox.NoButtons)
        self.pin_radius.setAlignment(Qt.AlignCenter)
        self.pin_radius.setRange(8, 34)
        self.pin_radius.setValue(15)
        self.pin_radius.setSuffix(" px")
        self.pin_radius.valueChanged.connect(self.settings)
        less = button("−", self.pin_radius.stepDown, "step")
        more = button("+", self.pin_radius.stepUp, "step")
        for b in (less, more):
            b.setFixedSize(26, 30)
        self.pin_radius.setFixedWidth(58)
        self.pin_radius.setToolTip("오버레이에 표시할 핀 반경")
        side.addLayout(
            row(self.done_check, None, label("반경", "sub"), less, self.pin_radius, more, spacing=4)
        )
        self.alpha = QSlider(Qt.Horizontal)
        self.alpha.setRange(20, 100)
        self.alpha.setValue(92)
        self.opacity_label = label("92%", "sub")
        self.alpha.valueChanged.connect(self.settings)
        side.addLayout(row(label("불투명도", "sub"), self.alpha, self.opacity_label))
        self.toggle = button("오버레이 시작", self.start_stop, "action")
        self.toggle.setMinimumHeight(43)
        side.addWidget(self.toggle)
        side.addStretch()
        side.addWidget(label("Ctrl + Alt 와 함께 누르세요", "section"))
        side.addLayout(row(label("F7    일시정지 / 재개", "sub"), None, label("F8    수집 체크", "sub")))
        side.addLayout(row(label("F9    완료 핀 표시", "sub"), None, label("F10    다음 지도", "sub")))
        self.status = label("사용할 수집 지도를 등록하세요.", "status", True)
        frame.addWidget(self.status)
        self.locked = (
            self.sample,
            self.list,
            self.edit_btn,
            self.delete_btn,
            self.paste,
            self.file,
            self.preview,
            self.targets,
            self.refresh_btn,
            self.restore,
        )

    def refresh_windows(self):
        prev = self.targets.currentData()
        self.targets.clear()
        self.targets.addItem("게임 창 선택", None)
        for title, data in desktop.windows():
            self.targets.addItem(title, list(data))
            if prev == list(data) or (prev is None and title.lower() in desktop.TITLES):
                self.targets.setCurrentIndex(self.targets.count() - 1)

    def update_buttons(self):
        for widget in self.locked:
            widget.setEnabled(not self.live)
        for widget in (self.edit_btn, self.delete_btn, self.preview, self.restore, self.list):
            widget.setEnabled(bool(self.sheet) and not self.live)
        self.toggle.setEnabled(bool(self.sheet) and desktop.WINDOWS)
        self.toggle.setText("오버레이 종료" if self.live else "오버레이 시작")

    def load_list(self, key=None):
        self.list.blockSignals(True)
        self.list.clear()
        for i, name in self.store.items():
            self.list.addItem(name, i)
        if key is not None:
            self.list.setCurrentIndex(max(0, self.list.findData(key)))
        if not self.list.count():
            self.list.addItem("등록된 지도 없음", None)
        self.list.blockSignals(False)
        self.select()

    def select(self):
        key = self.list.currentData()
        self.invalidate()
        self.sheet = None
        try:
            if key is not None:
                self.sheet = self.store.read(key)
        except (ValueError, OSError) as e:
            warn(self, e)
        self.view.image(self.sheet.web if self.sheet else None)
        self.draw()
        self.update_buttons()
        if self.live:
            if self.sheet:
                self.tracker = Tracker(self.sheet.base)
            else:
                self.stop()
        elif self.sheet:
            self.status.setText(
                "선택한 게임 창이 앞에 있을 때만 화면을 분석합니다. 창 모드에서 지도를 열어 보세요."
            )
        else:
            self.status.setText("먼저 핀을 등록하세요. 이미지는 선택한 영역만 이 PC에 저장합니다.")

    def draw(self):
        sheet = self.sheet
        self.view.pins = []
        if sheet:
            h, w = sheet.web.shape[:2]
            self.view.kind = sheet.kind
            self.view.pins = [(x, y, d) for _, x, y, d in project(sheet.points, (1, 0, 0), w, h)]
            basis = "게임 지도 보정" if sheet.calibrated else "맵스 기준"
            self.kind.setText(f"{KINDS[sheet.kind]}   ·   {basis}")
            self.stat.setText(f"{sheet.done} / {len(sheet.points)}")
            self.progress.setRange(0, max(1, len(sheet.points)))
            self.progress.setValue(sheet.done)
        else:
            self.kind.setText("등록된 핀 없음")
            self.stat.setText("0 / 0")
            self.progress.setValue(0)
        self.view.update()

    def settings(self):
        self.opacity_label.setText(f"{self.alpha.value()}%")
        if self.live:
            self.render()

    def create_sheet(self, clipboard):
        if self.live:
            return
        image = receive(self, clipboard)
        if image is None:
            return
        cropped, box = get_cropped(self, image)
        if cropped is not None:
            self.run_editor(
                Editor(
                    self, Sheet(f"수집 지도 {len(self.store.items()) + 1}", 0, cropped), box, image.shape
                )
            )

    def edit(self):
        if self.sheet:
            self.run_editor(Editor(self, self.store.read(self.sheet.id)))

    def run_editor(self, dialog):
        try:
            while dialog.exec() == QDialog.Accepted:
                try:
                    self.store.save(dialog.sheet)
                except (OSError, ValueError, sqlite3.Error, cv2.error) as exc:
                    warn(self, "저장할 수 없습니다. 디스크 여유 공간을 확인하세요. " + str(exc))
                    continue
                self.load_list(dialog.sheet.id)
                break
        finally:
            dialog.deleteLater()

    def demo(self):
        from demo import demo

        web, clean, game = demo()
        sheet = Sheet("예시  ·  가상 섬", 0, web)
        sheet.add(detect_pins(clean, web))
        preview = MatchPreview(self, sheet, game)
        preview.setWindowTitle("예시  ·  실제 게임과 무관한 가상 지도")
        preview.exec()
        preview.deleteLater()

    def preview_frame(self, clipboard):
        frame = receive(self, clipboard)
        if frame is not None and self.sheet:
            preview = MatchPreview(self, self.sheet, frame)
            preview.exec()
            preview.deleteLater()

    def remove(self):
        if (
            self.sheet
            and QMessageBox.question(
                self,
                "지도 삭제",
                "선택한 지도와 수집 기록을 삭제할까요?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            == QMessageBox.Yes
        ):
            self.store.remove(self.sheet.id)
            self.load_list()

    def reset_checks(self):
        if (
            self.sheet
            and self.sheet.done
            and QMessageBox.question(
                self,
                "수집 초기화",
                "이 지도의 수집 체크를 모두 해제할까요?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            == QMessageBox.Yes
        ):
            for p in self.sheet.points:
                p[2] = False
            self.persist()

    def persist(self):
        try:
            self.store.progress(self.sheet)
        except (ValueError, sqlite3.Error, OSError) as e:
            if self.live:
                self.stop()
            self.load_list(self.sheet.id)
            warn(self, "수집 상태 저장 실패. " + str(e))
            return
        self.draw()
        if self.live:
            self.render()

    def mark(self, i):
        if i is not None and self.sheet:
            point = self.sheet.points[i]
            point[2] = not point[2]
            self.persist()

    def local_mark(self, x, y, right):
        if self.sheet and not right:
            h, w = self.sheet.web.shape[:2]
            self.mark(
                nearest(project(self.sheet.points, (1, 0, 0), w, h), x, y, 16 / self.view.transform()[0])
            )

    def invalidate(self):
        self.epoch += 1
        self.result = self.rect = None
        self.overlay.hide()

    def start_stop(self):
        if self.live:
            self.stop()
            return
        target = self.targets.currentData()
        if not target or not self.sheet:
            warn(self, "원신을 창 모드로 실행한 후 새로고침하고 게임 창을 선택하세요.")
            return
        if not any(tuple(target) == item for _, item in desktop.windows()):
            self.refresh_windows()
            warn(self, "선택한 창이 닫혔습니다. 게임 창을 다시 선택하세요.")
            return
        if (
            QMessageBox.question(
                self,
                "화면 인식 시작",
                f"대상 창  ·  {self.targets.currentText()}\n\n선택한 창이 앞에 있을 때 화면에 보이는 해당 영역을 분석합니다. "
                "그 위에 겹친 창도 포함될 수 있습니다. 실시간 화면은 저장하거나 전송하지 않습니다.\n\n"
                "비공식 프로그램입니다. 원신의 이용 허용이나 계정 안전을 보장할 수 없습니다. 시작할까요?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            != QMessageBox.Yes
        ):
            return
        self.tracker = Tracker(self.sheet.base)
        self.target = tuple(target)
        self.paused = False
        self.live = True
        self.invalidate()
        self.update_buttons()
        failed = desktop.keys(int(self.winId()), True)
        if failed:
            warn(self, "다른 프로그램이 사용 중인 단축키입니다. Ctrl + Alt + " + ", ".join(failed))
        self.status.setText("원신으로 전환해 전체 지도를 여세요.")
        self.timer.start()

    def stop(self):
        self.live = False
        self.timer.stop()
        self.invalidate()
        desktop.keys(int(self.winId()), False)
        self.tracker = self.target = None
        self.update_buttons()
        self.status.setText("오버레이를 종료했습니다. 화면 분석이 중단되었습니다.")

    def tick(self):
        if not self.live:
            return
        now = monotonic()
        current = None if self.paused else desktop.active_rect(self.target)
        if self.rect != current:
            self.invalidate()
            self.rect = current
        if current is None:
            self.status.setText(
                "일시정지  ·  게임 창에서 Ctrl + Alt + F7로 재개하세요."
                if self.paused
                else "대기 중  ·  선택한 게임 창으로 전환하고 M으로 지도를 여세요."
            )
        if self.result and now - self.last_match > 0.65:
            self.result = None
            self.overlay.hide()
        if self.future is not None and self.future.done():
            pending, self.future = self.future, None
            if current and self.submitted == self.epoch and now - self.sent_at < 0.65:
                try:
                    self.result = pending.result()
                except (OSError, RuntimeError, ValueError, cv2.error, MemoryError) as e:
                    self.stop()
                    warn(self, e)
                    return
                self.last_match = self.sent_at
                self.render()
                self.next = max(self.sent_at + (0.095 if self.result else 0.31), now)
        if current and self.future is None and now >= self.next:
            self.sent_at, self.submitted = now, self.epoch
            self.future = self.executor.submit(locate, self.target, current, self.tracker)

    def render(self):
        if (
            not self.result
            or self.paused
            or not self.rect
            or not self.live
            or self.rect != desktop.active_rect(self.target)
            or monotonic() - self.last_match > 0.65
        ):
            self.overlay.hide()
            if self.live and not self.paused:
                self.status.setText("지형을 찾고 있습니다. 등록한 지역과 층, 확대 배율을 확인하세요.")
            return
        sheet = self.sheet
        draw = list(
            project(
                sheet.points,
                combine(sheet.mapping, self.result),
                *self.rect[2:],
                self.done_check.isChecked(),
            )
        )
        if not draw:
            self.overlay.hide()
        elif not self.overlay.present(
            self.rect, draw, sheet.kind, self.pin_radius.value(), self.alpha.value() / 100
        ):
            self.stop()
            warn(self, "오버레이 위치를 설정하지 못했습니다.")
            return
        self.status.setText(f"지도 인식 중  ·  {sheet.name}    화면 안에 {len(draw)}개")

    def hotkey(self, action):
        if not self.live or desktop.active_rect(self.target) is None:
            return
        if action == 1:
            self.paused = not self.paused
            self.invalidate()
        elif (
            action == 2
            and self.overlay.isVisible()
            and self.rect
            and self.rect == desktop.active_rect(self.target)
        ):
            pt = desktop.cursor()
            if pt and monotonic() - self.last_match < 0.5:
                self.mark(
                    nearest(
                        self.overlay.items,
                        pt[0] - self.rect[0],
                        pt[1] - self.rect[1],
                        self.pin_radius.value() + 5,
                    )
                )
        elif action == 3:
            self.done_check.toggle()
        elif action == 4 and self.list.count() > 1:
            self.list.setCurrentIndex((self.list.currentIndex() + 1) % self.list.count())

    def nativeEvent(self, eventType, message):
        if desktop.WINDOWS and bytes(eventType) in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            action = desktop.get_action(message)
            if action in desktop.HOTKEYS:
                self.hotkey(action)
                return True, 0
        return False, 0

    def closeEvent(self, event):
        if self.live:
            self.stop()
        self.overlay.close()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.store.db.close()
        event.accept()


def app_setup():
    cv2.setNumThreads(2)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("MapHalo")
    app.setStyle("Fusion")
    app.setFont(QFont("Malgun Gothic" if desktop.WINDOWS else "Noto Sans CJK KR"))
    app.setStyleSheet(STYLE)
    app.setWindowIcon(app_icon())
    return app


def main():
    app = app_setup()
    base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MapHalo"
    base.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(base / "session.lock"))
    if not lock.tryLock(0):
        warn(None, "MapHalo가 이미 실행 중이거나 데이터 폴더에 쓸 수 없습니다.")
        return 1
    window = Main(Store(base))
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
