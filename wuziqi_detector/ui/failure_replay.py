from __future__ import annotations

import argparse
import sys
from pathlib import Path

from wuziqi_detector.failure_games import (
    DEFAULT_FAILURE_GAMES_PATH,
    FailureGameRecord,
    board_at_ply,
    history_from_sequence,
    import_failure_sequence,
    load_failure_records,
)
from wuziqi_detector.game_logic import BLACK, WHITE

WINDOW_TITLE = "失败棋谱库 / 复盘"


def _load_qt():
    from PySide6 import QtCore, QtGui, QtWidgets

    return QtCore, QtGui, QtWidgets


def _record_label(record: FailureGameRecord) -> str:
    reason = record.eval or record.reason
    side = "黑方" if record.own_color == BLACK else "白方"
    return f"{record.id}  {reason}  {side}  {record.move_count}手"


def _stone_name(stone: int) -> str:
    if stone == BLACK:
        return "黑"
    if stone == WHITE:
        return "白"
    return "-"


def _build_qt_classes(QtCore, QtGui, QtWidgets):
    class BoardReplayWidget(QtWidgets.QWidget):
        def __init__(self, parent=None):
            super().__init__(parent)
            self._history: list[tuple[int, int, int]] = []
            self._ply = 0
            self.setMinimumSize(420, 420)

        def set_position(self, history: list[tuple[int, int, int]], ply: int) -> None:
            self._history = list(history)
            self._ply = max(0, min(int(ply), len(self._history)))
            self.update()

        def paintEvent(self, _event):
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

            side = min(self.width(), self.height()) - 28
            if side <= 0:
                return
            left = (self.width() - side) / 2
            top = (self.height() - side) / 2
            cell = side / 14

            board_rect = QtCore.QRectF(left - 13, top - 13, side + 26, side + 26)
            painter.setBrush(QtGui.QColor("#d6a85d"))
            painter.setPen(QtGui.QPen(QtGui.QColor("#9a6f35"), 2))
            painter.drawRoundedRect(board_rect, 8, 8)

            painter.setPen(QtGui.QPen(QtGui.QColor("#4f371d"), 1))
            for index in range(15):
                x = left + cell * index
                y = top + cell * index
                painter.drawLine(QtCore.QPointF(left, y), QtCore.QPointF(left + side, y))
                painter.drawLine(QtCore.QPointF(x, top), QtCore.QPointF(x, top + side))

            star_points = ((3, 3), (3, 11), (7, 7), (11, 3), (11, 11))
            painter.setBrush(QtGui.QColor("#4f371d"))
            painter.setPen(QtCore.Qt.NoPen)
            for row, col in star_points:
                painter.drawEllipse(
                    QtCore.QPointF(left + col * cell, top + row * cell),
                    max(2.5, cell * 0.08),
                    max(2.5, cell * 0.08),
                )

            visible = self._history[: self._ply]
            stone_radius = cell * 0.36
            for index, (row, col, stone) in enumerate(visible, start=1):
                center = QtCore.QPointF(left + col * cell, top + row * cell)
                if stone == BLACK:
                    painter.setBrush(QtGui.QColor("#161616"))
                    painter.setPen(QtGui.QPen(QtGui.QColor("#050505"), 1))
                    text_color = QtGui.QColor("#ffffff")
                else:
                    painter.setBrush(QtGui.QColor("#f7f4ec"))
                    painter.setPen(QtGui.QPen(QtGui.QColor("#c8c0b3"), 1))
                    text_color = QtGui.QColor("#202832")
                painter.drawEllipse(center, stone_radius, stone_radius)

                if index == self._ply:
                    painter.setBrush(QtCore.Qt.NoBrush)
                    painter.setPen(QtGui.QPen(QtGui.QColor("#e75238"), 3))
                    painter.drawEllipse(center, stone_radius + 4, stone_radius + 4)

                painter.setPen(text_color)
                font = painter.font()
                font.setPointSize(max(7, int(cell * 0.20)))
                font.setBold(index == self._ply)
                painter.setFont(font)
                text_rect = QtCore.QRectF(
                    center.x() - stone_radius,
                    center.y() - stone_radius,
                    stone_radius * 2,
                    stone_radius * 2,
                )
                painter.drawText(text_rect, QtCore.Qt.AlignCenter, str(index))

    class FailureReplayWindow(QtWidgets.QMainWindow):
        def __init__(self, path: Path):
            super().__init__()
            self.path = Path(path)
            self.records: list[FailureGameRecord] = []
            self.history: list[tuple[int, int, int]] = []
            self.current_record: FailureGameRecord | None = None
            self.current_ply = 0

            self.setWindowTitle(WINDOW_TITLE)
            self.resize(1180, 760)
            self.setMinimumSize(1000, 650)

            self.record_list = QtWidgets.QListWidget()
            self.record_list.currentRowChanged.connect(self._select_record)
            self.search_box = QtWidgets.QLineEdit()
            self.search_box.setPlaceholderText("搜索棋谱、原因、ID")
            self.search_box.textChanged.connect(self._refresh_record_list)
            self.board = BoardReplayWidget()
            self.sequence_label = QtWidgets.QLabel("未选择棋谱")
            self.sequence_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            self.detail_label = QtWidgets.QLabel("")
            self.move_table = QtWidgets.QTableWidget(0, 3)
            self.move_table.setHorizontalHeaderLabels(["手数", "颜色", "坐标"])
            self.move_table.horizontalHeader().setStretchLastSection(True)
            self.move_table.verticalHeader().setVisible(False)
            self.move_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.move_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            self.status = QtWidgets.QStatusBar()
            self.setStatusBar(self.status)

            self._build_layout()
            self._load_records()

        def _build_layout(self) -> None:
            root = QtWidgets.QWidget()
            self.setCentralWidget(root)
            outer = QtWidgets.QVBoxLayout(root)
            outer.setContentsMargins(12, 12, 12, 12)
            outer.setSpacing(10)

            title_row = QtWidgets.QHBoxLayout()
            title = QtWidgets.QLabel(WINDOW_TITLE)
            title_font = title.font()
            title_font.setPointSize(15)
            title_font.setBold(True)
            title.setFont(title_font)
            refresh_button = QtWidgets.QPushButton("刷新记录")
            refresh_button.clicked.connect(self._load_records)
            import_button = QtWidgets.QPushButton("导入棋谱")
            import_button.clicked.connect(self._import_sequence)
            copy_button = QtWidgets.QPushButton("复制棋谱")
            copy_button.clicked.connect(self._copy_sequence)
            title_row.addWidget(title)
            title_row.addStretch(1)
            title_row.addWidget(import_button)
            title_row.addWidget(copy_button)
            title_row.addWidget(refresh_button)
            outer.addLayout(title_row)

            splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
            splitter.addWidget(self._build_sidebar())
            splitter.addWidget(self._build_viewer())
            splitter.setSizes([330, 850])
            outer.addWidget(splitter, 1)
            outer.addLayout(self._build_controls())

        def _build_sidebar(self):
            panel = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(panel)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(8)
            layout.addWidget(self.search_box)
            layout.addWidget(self.record_list, 1)
            return panel

        def _build_viewer(self):
            panel = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(panel)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(8)
            layout.addWidget(self.sequence_label)

            body = QtWidgets.QHBoxLayout()
            body.addWidget(self.board, 2)
            side = QtWidgets.QVBoxLayout()
            side.addWidget(self.detail_label)
            side.addWidget(self.move_table, 1)
            body.addLayout(side, 1)
            layout.addLayout(body, 1)
            return panel

        def _build_controls(self):
            controls = QtWidgets.QHBoxLayout()
            controls.setSpacing(8)
            for text, slot in (
                ("回到开局", self._go_start),
                ("上一步", self._previous_ply),
                ("下一步", self._next_ply),
                ("跳到终局", self._go_end),
            ):
                button = QtWidgets.QPushButton(text)
                button.clicked.connect(slot)
                controls.addWidget(button)
            controls.addStretch(1)
            mark_button = QtWidgets.QPushButton("标记为训练样本")
            mark_button.clicked.connect(lambda: self.status.showMessage("已保留为训练样本候选", 3000))
            controls.addWidget(mark_button)
            return controls

        def _load_records(self) -> None:
            self.records = load_failure_records(self.path)
            self._refresh_record_list()
            self.status.showMessage(f"已加载 {len(self.records)} 条失败棋谱", 3000)

        def _select_sequence(self, sequence: str) -> None:
            for row in range(self.record_list.count()):
                item = self.record_list.item(row)
                record = item.data(QtCore.Qt.UserRole)
                if record.sequence == sequence:
                    self.record_list.setCurrentRow(row)
                    return

        def _refresh_record_list(self) -> None:
            query = self.search_box.text().strip().lower()
            self.record_list.clear()
            for record in self.records:
                text = f"{record.id} {record.sequence} {record.reason} {record.eval}".lower()
                if query and query not in text:
                    continue
                item = QtWidgets.QListWidgetItem(_record_label(record))
                item.setData(QtCore.Qt.UserRole, record)
                self.record_list.addItem(item)
            if self.record_list.count():
                self.record_list.setCurrentRow(0)
            else:
                self._show_empty()

        def _import_sequence(self) -> None:
            sequence, accepted = QtWidgets.QInputDialog.getText(
                self,
                "导入失败棋谱",
                "输入棋谱字符串，例如：j9g9h7e9g10e10g8",
            )
            if not accepted:
                return
            sequence = sequence.strip()
            if not sequence:
                self.status.showMessage("未输入棋谱", 3000)
                return
            try:
                record, appended = import_failure_sequence(self.path, sequence, own_color=WHITE)
            except ValueError as exc:
                QtWidgets.QMessageBox.warning(self, "导入失败", f"棋谱格式无效：{exc}")
                return
            self.search_box.clear()
            self._load_records()
            self._select_sequence(record.sequence)
            message = "已导入失败棋谱" if appended else "棋谱已存在，已打开原记录"
            self.status.showMessage(f"{message}：{record.sequence}", 4000)

        def _select_record(self, row: int) -> None:
            if row < 0:
                return
            item = self.record_list.item(row)
            if item is None:
                return
            record = item.data(QtCore.Qt.UserRole)
            self.current_record = record
            self.history = history_from_sequence(record.sequence)
            self.current_ply = len(self.history)
            self._render_position()

        def _show_empty(self) -> None:
            self.current_record = None
            self.history = []
            self.current_ply = 0
            self.board.set_position([], 0)
            self.sequence_label.setText("暂无失败棋谱")
            self.detail_label.setText("")
            self.move_table.setRowCount(0)

        def _render_position(self) -> None:
            if self.current_record is None:
                self._show_empty()
                return
            self.current_ply = max(0, min(self.current_ply, len(self.history)))
            self.board.set_position(self.history, self.current_ply)
            board_at_ply(self.history, self.current_ply)
            current_move = "-"
            if self.current_ply:
                row, col, _stone = self.history[self.current_ply - 1]
                current_move = f"{chr(ord('a') + col)}{15 - row}"
            self.sequence_label.setText(self.current_record.sequence)
            self.detail_label.setText(
                "\n".join(
                    [
                        f"失败原因：{self.current_record.eval or self.current_record.reason}",
                        f"记录方：{_stone_name(self.current_record.own_color)}",
                        f"进度：第 {self.current_ply} / {len(self.history)} 手",
                        f"当前落子：{current_move}",
                    ]
                )
            )
            self._render_move_table()

        def _render_move_table(self) -> None:
            self.move_table.setRowCount(len(self.history))
            for index, (row, col, stone) in enumerate(self.history):
                code = f"{chr(ord('a') + col)}{15 - row}"
                for column, value in enumerate((str(index + 1), _stone_name(stone), code)):
                    item = QtWidgets.QTableWidgetItem(value)
                    if index + 1 == self.current_ply:
                        item.setBackground(QtGui.QColor("#d8eeeb"))
                    self.move_table.setItem(index, column, item)
            if self.current_ply:
                self.move_table.selectRow(self.current_ply - 1)

        def _go_start(self) -> None:
            self.current_ply = 0
            self._render_position()

        def _previous_ply(self) -> None:
            self.current_ply -= 1
            self._render_position()

        def _next_ply(self) -> None:
            self.current_ply += 1
            self._render_position()

        def _go_end(self) -> None:
            self.current_ply = len(self.history)
            self._render_position()

        def _copy_sequence(self) -> None:
            if self.current_record is None:
                return
            QtWidgets.QApplication.clipboard().setText(self.current_record.sequence)
            self.status.showMessage("已复制棋谱", 3000)

    return BoardReplayWidget, FailureReplayWindow


def run_replay_viewer(path: str | Path = DEFAULT_FAILURE_GAMES_PATH) -> int:
    QtCore, QtGui, QtWidgets = _load_qt()
    _board_widget, window_class = _build_qt_classes(QtCore, QtGui, QtWidgets)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    window = window_class(Path(path))
    window.show()
    return int(app.exec())


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="打开失败棋谱库复盘器。")
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_FAILURE_GAMES_PATH),
        help="失败棋谱 JSONL 文件路径，默认 data/failure_games.jsonl。",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    return run_replay_viewer(args.path)


if __name__ == "__main__":
    raise SystemExit(main())
