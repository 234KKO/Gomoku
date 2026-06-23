from __future__ import annotations

import tkinter as tk

from wuziqi_detector.screen_capture import normalize_rect


class ScreenSelectionOverlay(tk.Toplevel):
    def __init__(self, parent, on_selected):
        super().__init__(parent)
        self.parent = parent
        self.on_selected = on_selected
        self.start = None
        self.rect_id = None

        self.attributes("-fullscreen", True)
        self.attributes("-topmost", True)
        self.attributes("-alpha", 0.28)
        self.configure(cursor="crosshair", bg="black")

        self.canvas = tk.Canvas(self, bg="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(
            self.winfo_screenwidth() // 2,
            40,
            text="拖拽框选五子棋棋盘区域，按 Esc 取消",
            fill="white",
            font=("Microsoft YaHei UI", 18, "bold"),
        )

        self.bind("<Escape>", lambda _event: self.destroy())
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.focus_force()

    def _on_press(self, event):
        self.start = (event.x_root, event.y_root)
        self.rect_id = self.canvas.create_rectangle(
            event.x,
            event.y,
            event.x,
            event.y,
            outline="#32d583",
            width=3,
        )

    def _on_drag(self, event):
        if self.rect_id is None:
            return
        start_x = self.start[0] - self.winfo_rootx()
        start_y = self.start[1] - self.winfo_rooty()
        self.canvas.coords(self.rect_id, start_x, start_y, event.x, event.y)

    def _on_release(self, event):
        if self.start is None:
            self.destroy()
            return

        rect = normalize_rect(self.start, (event.x_root, event.y_root), min_size=30)
        self.destroy()
        if rect is not None:
            self.parent.after(120, lambda: self.on_selected(rect))


class BoardQuadCalibrationOverlay(tk.Toplevel):
    def __init__(self, parent, on_selected):
        super().__init__(parent)
        self.parent = parent
        self.on_selected = on_selected
        self.points: list[tuple[int, int]] = []
        self.marker_ids: list[int] = []
        self.line_ids: list[int] = []

        self.attributes("-fullscreen", True)
        self.attributes("-topmost", True)
        self.attributes("-alpha", 0.32)
        self.configure(cursor="crosshair", bg="black")

        self.canvas = tk.Canvas(self, bg="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.prompt_id = self.canvas.create_text(
            self.winfo_screenwidth() // 2,
            40,
            text="依次点击棋盘四角，按 Esc 取消",
            fill="white",
            font=("Microsoft YaHei UI", 18, "bold"),
        )

        self.bind("<Escape>", lambda _event: self.destroy())
        self.canvas.bind("<Button-1>", self._on_click)
        self.focus_force()

    def _on_click(self, event):
        if len(self.points) >= 4:
            return
        screen_point = (int(event.x_root), int(event.y_root))
        self.points.append(screen_point)

        radius = 6
        marker_id = self.canvas.create_oval(
            event.x - radius,
            event.y - radius,
            event.x + radius,
            event.y + radius,
            outline="#32d583",
            fill="#32d583",
            width=2,
        )
        self.marker_ids.append(marker_id)
        self.canvas.create_text(
            event.x + 14,
            event.y - 14,
            text=str(len(self.points)),
            fill="white",
            font=("Microsoft YaHei UI", 12, "bold"),
        )

        if len(self.points) > 1:
            previous_x = self.points[-2][0] - self.winfo_rootx()
            previous_y = self.points[-2][1] - self.winfo_rooty()
            line_id = self.canvas.create_line(
                previous_x,
                previous_y,
                event.x,
                event.y,
                fill="#32d583",
                width=3,
            )
            self.line_ids.append(line_id)

        remaining = 4 - len(self.points)
        if remaining:
            self.canvas.itemconfigure(self.prompt_id, text=f"继续点击剩余 {remaining} 个角，按 Esc 取消")
            return

        self.destroy()
        self.parent.after(120, lambda: self.on_selected(list(self.points)))
