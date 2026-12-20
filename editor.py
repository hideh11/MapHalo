"""Create a local sheet from screenshots and review the pins before saving."""

from copy import deepcopy

from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLineEdit,
    QMenu,
    QVBoxLayout,
)

from model import KINDS, align, nearest, project
from similar import similar_pins
from vision import Tracker, detect_pins
from widgets import CropDialog, MapView, button, fit_dialog, label, receive, row, warn


def pick_source(parent, callback):
    menu = QMenu(parent)
    menu.addAction("클립보드에서 붙여넣기", lambda: callback(True))
    menu.addAction("이미지 파일 선택", lambda: callback(False))
    return menu


def get_cropped(parent, image):
    dialog = CropDialog(parent, image)
    try:
        if dialog.exec() != QDialog.Accepted:
            return None, None
        x, y, right, bottom = dialog.box
        return image[y:bottom, x:right].copy(), dialog.box
    finally:
        dialog.deleteLater()


class Calibration(QDialog):
    def __init__(self, parent, sheet, game):
        super().__init__(parent)
        self.setWindowTitle("지도 위치 보정")
        self.sheet = sheet
        self.game_img = game
        self.mapping = None
        self.left = MapView()
        self.right = MapView()
        self.left.image(sheet.web)
        self.right.image(game)
        self.right.kind = sheet.kind
        self.left.clicked.connect(lambda x, y, r: self.mark(self.left, x, y, r))
        self.right.clicked.connect(lambda x, y, r: self.mark(self.right, x, y, r))
        self.status = label("", "status", True)
        self.apply_btn = button("보정 저장", self.accept, "action")
        self.apply_btn.setEnabled(False)
        layout = QVBoxLayout(self)
        layout.addWidget(label("두 지도의 같은 위치를 짚어 주세요", "big"))
        layout.addWidget(
            label(
                "양쪽 지도에서 멀리 떨어진 지점 두 곳을 같은 순서로 클릭하세요. 우클릭으로 직전 지점을 취소합니다.",
                "sub",
                True,
            )
        )
        sides = QHBoxLayout()
        for title, pane in (("원신 맵스", self.left), ("게임 지도", self.right)):
            col = QVBoxLayout()
            col.addWidget(label(title, "section"))
            col.addWidget(pane, 1)
            sides.addLayout(col, 1)
        layout.addLayout(sides, 1)
        layout.addWidget(self.status)
        layout.addLayout(
            row(
                button("다시 짚기", self.reset),
                button("자동 맞춤", self.auto),
                None,
                button("취소", self.reject),
                self.apply_btn,
            )
        )
        self.auto()
        fit_dialog(self, 1280, 750)

    def auto(self):
        self.reset()
        match = Tracker(self.sheet.web).locate(self.game_img)
        if match:
            self.preview(tuple(match[:3]), "자동 정렬")
        else:
            self.status.setText(
                "자동 정렬이 어렵습니다. 양쪽에서 같은 워프 지점이나 해안선의 모서리 두 곳을 짚어 주세요."
            )

    def reset(self):
        self.mapping = None
        self.apply_btn.setEnabled(False)
        for pane in (self.left, self.right):
            pane.anchors, pane.pins = [], []
            pane.reset()
        self.status.setText("왼쪽에서 1번, 2번을 짚고 오른쪽에서도 같은 순서로 짚으세요.")

    def mark(self, pane, x, y, remove):
        if remove:
            if pane.anchors:
                pane.anchors.pop()
        elif len(pane.anchors) < 2:
            pane.anchors.append((x, y))
        else:
            return
        self.apply_btn.setEnabled(False)
        self.right.pins = []
        self.right.update()
        pane.update()
        a, b = self.left.anchors, self.right.anchors
        self.status.setText(f"맵스 {len(a)}/2     게임 지도 {len(b)}/2")
        if len(a) == len(b) == 2:
            try:
                self.preview(align(a, b), "두 지점 보정")
            except ValueError as e:
                self.status.setText(str(e))

    def preview(self, mapping, method):
        self.mapping = mapping
        h, w = self.game_img.shape[:2]
        self.right.pins = [(x, y, d) for _, x, y, d in project(self.sheet.points, mapping, w, h)]
        self.right.update()
        n = len(self.right.pins)
        self.status.setText(
            f"{method}  ·  화면 안에 {n}개 표시. 다른 지형지물 근처의 핀도 제자리에 있는지 확인하세요."
            if n
            else "오른쪽 지도 안에 핀이 없습니다. 같은 지역이 보이는 화면을 사용하세요."
        )
        self.apply_btn.setEnabled(bool(n))


class Editor(QDialog):
    def __init__(self, parent, sheet, crop=None, original_shape=None):
        super().__init__(parent)
        self.setWindowTitle("MapHalo  ·  수집 지도 편집")
        self.sheet = sheet
        self.crop = crop
        self.original_shape = original_shape
        self.history = []
        self.name = QLineEdit(sheet.name)
        self.name.setMaxLength(42)
        self.name.setPlaceholderText("예시  ·  몬드 동쪽 지상")
        self.kind = QComboBox()
        self.kind.addItems(KINDS)
        self.kind.setCurrentIndex(sheet.kind)
        self.kind.currentIndexChanged.connect(self.change_kind)
        self.view = MapView()
        self.view.image(sheet.web)
        self.view.outline = True
        self.view.clicked.connect(self.edit)
        self.count = label("", "stat")
        self.status = label("불러온 화면에서 찾을 핀 하나의 중앙을 클릭하세요.", "status", True)
        self.options = QButtonGroup(self)
        self.choose = button("같은 핀 찾기", self.hint)
        self.single = button("한 개씩 추가", self.hint)
        for b in (self.choose, self.single):
            b.setCheckable(True)
            self.options.addButton(b)
        self.choose.setChecked(not sheet.points)
        self.single.setChecked(bool(sheet.points))
        self.previous = button("되돌리기", self.undo)
        self.save = button("지도 저장", self.finish, "action")
        self.align_state = label("", "section")
        self.clear_cal = button("보정 해제", self.clear_alignment, "link")
        diff = button("핀 끈 화면과 비교", lambda: None)
        diff.setMenu(pick_source(self, self.difference))
        calibrate = button("게임 지도 보정", lambda: None)
        calibrate.setMenu(pick_source(self, self.calibrate))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)
        header = row(label("지도 이름"), self.name, label("핀 모양"), self.kind, self.count)
        header.setStretch(1, 1)
        layout.addLayout(header)
        layout.addLayout(
            row(
                self.choose, self.single, diff, None, self.previous, button("화면 맞춤", self.view.reset)
            )
        )
        layout.addWidget(self.view, 1)
        layout.addWidget(
            label(
                "우클릭으로 핀 삭제    ·    휠로 확대    ·    확대한 상태로 드래그해 이동    ·    노란 원이 저장될 위치입니다.",
                "sub",
                True,
            )
        )
        layout.addWidget(self.status)
        layout.addLayout(
            row(
                calibrate, self.align_state, self.clear_cal, None, button("취소", self.reject), self.save
            )
        )
        self.refresh()
        if sheet.points:
            self.hint()
        fit_dialog(self)

    def hint(self):
        self.status.setText(
            "같은 모양으로 표시할 핀의 중앙을 클릭하세요."
            if self.choose.isChecked()
            else "빠진 위치를 클릭해 추가하세요. 우클릭하면 가장 가까운 핀이 삭제됩니다."
        )

    def change_kind(self, i):
        self.sheet.kind = i
        self.refresh()

    def refresh(self):
        self.view.pins = self.sheet.points
        self.view.radius = 10
        self.view.update()
        self.count.setText(f"  {len(self.sheet.points)}개")
        self.previous.setEnabled(bool(self.history))
        self.save.setEnabled(bool(self.sheet.points))
        self.align_state.setText("게임 지도 기준" if self.sheet.calibrated else "맵스 기준")
        self.clear_cal.setVisible(self.sheet.calibrated)

    def clear_alignment(self):
        self.sheet.reference = None
        self.sheet.mapping = (1.0, 0.0, 0.0)
        self.sheet.calibrated = False
        self.status.setText("맵스 원본을 기준으로 사용합니다. 지도 저장을 눌러 적용하세요.")
        self.refresh()

    def checkpoint(self):
        self.history = (self.history + [deepcopy(self.sheet.points)])[-30:]

    def undo(self):
        if self.history:
            self.sheet.points = self.history.pop()
            self.refresh()
            self.hint()

    def add_many(self, points):
        if not points:
            self.status.setText("후보가 없습니다. 다른 핀을 선택하거나 한 개씩 추가하세요.")
            return
        n = len(self.sheet.points)
        self.checkpoint()
        self.sheet.add(points, 8)
        self.single.setChecked(True)
        self.status.setText(
            f"{len(self.sheet.points) - n}개 추가. 누락된 핀은 클릭해 추가하고 잘못 잡힌 핀은 우클릭으로 지우세요."
        )
        self.refresh()

    def edit(self, x, y, remove):
        if remove:
            idx = nearest(
                ((i, *p) for i, p in enumerate(self.sheet.points)), x, y, 16 / self.view.transform()[0]
            )
            if idx is not None:
                self.checkpoint()
                self.sheet.points.pop(idx)
                self.refresh()
        elif self.choose.isChecked():
            try:
                self.add_many(similar_pins(self.sheet.web, x, y))
            except ValueError as exc:
                self.status.setText(str(exc) + "  한 개씩 추가하거나 핀 끈 화면과 비교할 수도 있습니다.")
        else:
            self.checkpoint()
            self.sheet.add([(x, y)], 3)
            self.refresh()

    def difference(self, clipboard):
        img = receive(self, clipboard)
        if img is None:
            return
        if self.crop and img.shape == self.original_shape:
            x, y, r, b = self.crop
            img = img[y:b, x:r].copy()
        try:
            pins = detect_pins(img, self.sheet.web)
        except ValueError as exc:
            warn(self, exc)
            return
        if not self.sheet.calibrated:
            self.sheet.reference = img
        self.add_many(pins)

    def calibrate(self, clipboard):
        if not self.sheet.points:
            warn(self, "먼저 핀을 하나 이상 등록하세요.")
            return
        img = receive(self, clipboard)
        if img is None:
            return
        game, _ = get_cropped(self, img)
        if game is not None:
            dialog = Calibration(self, self.sheet, game)
            if dialog.exec() == QDialog.Accepted:
                self.sheet.mapping = dialog.mapping
                self.sheet.reference = game
                self.sheet.calibrated = True
                self.status.setText(
                    "이제 게임 지도 캡처를 기준으로 지형을 찾습니다. 지도 저장을 눌러 적용하세요."
                )
                self.refresh()
            dialog.deleteLater()

    def finish(self):
        if not self.name.text().strip():
            warn(self, "지도 이름을 적어 주세요.")
            return
        self.sheet.name = self.name.text().strip()
        self.accept()
