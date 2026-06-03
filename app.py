import tkinter as tk
import ctypes
import logging
import time
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageGrab, ImageTk

from wuziqi_detector import detect_board, draw_detection
from wuziqi_detector.logging_utils import configure_logging
from wuziqi_detector.screen_capture import normalize_rect, pil_image_to_bgr, scale_rect


logger = logging.getLogger(__name__)


def enable_windows_dpi_awareness():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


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


class WuziqiDetectorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("五子棋棋盘检测")
        self.geometry("1180x760")
        self.minsize(960, 620)

        self.image_bgr = None
        self.result_image_bgr = None
        self.preview_ref = None
        self.last_selection_screen_size = None
        self.show_result = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="请选择一张五子棋棋盘图片。")

        self._build_ui()

    def _build_ui(self):
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        sidebar = ttk.Frame(self, padding=18)
        sidebar.grid(row=0, column=0, sticky="ns")

        title = ttk.Label(sidebar, text="五子棋检测", font=("Microsoft YaHei UI", 18, "bold"))
        title.grid(row=0, column=0, sticky="w", pady=(0, 16))

        self.open_button = ttk.Button(sidebar, text="打开图片", command=self.open_image)
        self.open_button.grid(row=1, column=0, sticky="ew", pady=4)
        self.select_button = ttk.Button(sidebar, text="框选屏幕区域", command=self.select_screen_region)
        self.select_button.grid(row=2, column=0, sticky="ew", pady=4)
        self.detect_button = ttk.Button(sidebar, text="开始检测", command=self.detect_current_image)
        self.detect_button.grid(row=3, column=0, sticky="ew", pady=4)
        ttk.Checkbutton(
            sidebar,
            text="显示检测叠加结果",
            variable=self.show_result,
            command=self.refresh_preview,
        ).grid(row=4, column=0, sticky="w", pady=(14, 4))

        ttk.Separator(sidebar).grid(row=5, column=0, sticky="ew", pady=18)

        notes = (
            "算法流程：\n"
            "1. 灰度化与直方图均衡\n"
            "2. 高斯滤波与 Canny 边缘\n"
            "3. 霍夫直线检测\n"
            "4. 横纵线聚类成 15x15\n"
            "5. 计算交点并绘制结果"
        )
        ttk.Label(sidebar, text=notes, justify="left", wraplength=220).grid(row=6, column=0, sticky="w")

        ttk.Separator(sidebar).grid(row=7, column=0, sticky="ew", pady=18)
        ttk.Label(sidebar, textvariable=self.status_var, justify="left", wraplength=230).grid(row=8, column=0, sticky="w")

        preview_frame = ttk.Frame(self, padding=(0, 18, 18, 18))
        preview_frame.grid(row=0, column=1, sticky="nsew")
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(0, weight=1)

        self.preview_label = ttk.Label(preview_frame, anchor="center")
        self.preview_label.grid(row=0, column=0, sticky="nsew")
        self.preview_label.bind("<Configure>", lambda _event: self.refresh_preview())

    def open_image(self):
        file_path = filedialog.askopenfilename(
            title="选择棋盘图片",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("所有文件", "*.*"),
            ],
        )
        if not file_path:
            return

        image = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)

        if image is None:
            messagebox.showerror("读取失败", "无法读取这张图片，请换一张常见格式的图片。")
            return

        self.image_bgr = image
        self.result_image_bgr = None
        logger.info("opened image path=%s shape=%s", file_path, image.shape)
        self.status_var.set(f"已打开：{Path(file_path).name}\n点击“开始检测”查看结果。")
        self.refresh_preview()

    def detect_current_image(self):
        if self.image_bgr is None:
            messagebox.showinfo("还没有图片", "请先打开一张五子棋棋盘图片。")
            return

        self.status_var.set("正在检测，请稍等...")
        self._set_busy(True)
        self.update_idletasks()

        try:
            start_time = time.perf_counter()
            result = detect_board(self.image_bgr)
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.info(
                "ui detection completed found=%s method=%s elapsed_ms=%.2f horizontal_count=%s vertical_count=%s",
                result.found,
                result.method,
                elapsed_ms,
                len(result.horizontal_lines),
                len(result.vertical_lines),
            )
            self.result_image_bgr = draw_detection(self.image_bgr, result)

            if result.found:
                point_count = result.intersections.reshape(-1, 2).shape[0]
                black_count = int((result.stones == 1).sum()) if result.stones is not None else 0
                white_count = int((result.stones == 2).sum()) if result.stones is not None else 0
                black_positions = np.argwhere(result.stones == 1).tolist() if result.stones is not None else []
                white_positions = np.argwhere(result.stones == 2).tolist() if result.stones is not None else []
                logger.info(
                    "ui stones black_count=%s white_count=%s black_positions=%s white_positions=%s",
                    black_count,
                    white_count,
                    black_positions,
                    white_positions,
                )
                self.status_var.set(
                    f"检测成功\n方法：{result.method}\n横线：{len(result.horizontal_lines)} 条\n"
                    f"竖线：{len(result.vertical_lines)} 条\n交点：{point_count} 个\n"
                    f"黑棋：{black_count} 个\n白棋：{white_count} 个"
                )
            else:
                self.status_var.set(
                    f"未检测到完整 15x15 棋盘\n横线候选：{len(result.horizontal_lines)} 条\n"
                    f"竖线候选：{len(result.vertical_lines)} 条\n建议使用光照均匀、棋盘占画面较大的图片。"
                )
        except Exception as exc:
            messagebox.showerror("检测失败", f"检测过程中发生错误：{exc}")
            self.status_var.set("检测失败，请查看图片或重新框选区域。")
        finally:
            self._set_busy(False)
            self.refresh_preview()

    def select_screen_region(self):
        self.status_var.set("请在屏幕上拖拽框选五子棋棋盘区域。")
        self.iconify()
        self.after(250, self._open_screen_selection_overlay)

    def _open_screen_selection_overlay(self):
        self.last_selection_screen_size = (self.winfo_screenwidth(), self.winfo_screenheight())
        ScreenSelectionOverlay(self, self.capture_selected_region)

    def capture_selected_region(self, rect):
        self.deiconify()
        self.lift()
        try:
            full_screenshot = ImageGrab.grab(all_screens=True)
        except Exception as exc:
            messagebox.showerror("截图失败", f"无法截取屏幕区域：{exc}")
            return

        logical_size = self.last_selection_screen_size or full_screenshot.size
        scaled_rect = scale_rect(rect, logical_size, full_screenshot.size)
        screenshot = full_screenshot.crop(scaled_rect)
        logger.info(
            "screen captured logical_rect=%s logical_size=%s physical_size=%s scaled_rect=%s crop_size=%s",
            rect,
            logical_size,
            full_screenshot.size,
            scaled_rect,
            screenshot.size,
        )
        self.image_bgr = pil_image_to_bgr(screenshot)
        self.result_image_bgr = None
        left, top, right, bottom = scaled_rect
        self.status_var.set(f"已截取屏幕区域：{right - left} x {bottom - top}\n正在检测...")
        self.detect_current_image()

    def _set_busy(self, busy):
        state = "disabled" if busy else "normal"
        self.open_button.configure(state=state)
        self.select_button.configure(state=state)
        self.detect_button.configure(state=state)
        self.configure(cursor="watch" if busy else "")

    def refresh_preview(self):
        image = self._current_preview_image()
        if image is None:
            self.preview_label.configure(text="打开图片后将在这里预览", image="")
            return

        label_width = max(self.preview_label.winfo_width(), 1)
        label_height = max(self.preview_label.winfo_height(), 1)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        pil_image.thumbnail((label_width, label_height), Image.Resampling.LANCZOS)
        self.preview_ref = ImageTk.PhotoImage(pil_image)
        self.preview_label.configure(image=self.preview_ref, text="")

    def _current_preview_image(self):
        if self.show_result.get() and self.result_image_bgr is not None:
            return self.result_image_bgr
        return self.image_bgr


if __name__ == "__main__":
    enable_windows_dpi_awareness()
    log_file = configure_logging()
    logger.info("application started log_file=%s", log_file)
    app = WuziqiDetectorApp()
    app.mainloop()
