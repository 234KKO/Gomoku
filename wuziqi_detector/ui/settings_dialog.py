from __future__ import annotations

import os
import tkinter as tk
from tkinter import ttk

from wuziqi_detector.engine import CANDIDATE_RANGES


def open_settings_dialog(app):
    from app import (
        CLICK_MODE_DISPLAY_VALUES,
        DEFAULT_THINK_MODE,
        THINK_MODE_DISPLAY_VALUES,
        THINK_MODE_KEYS_BY_LABEL,
        _click_mode_key,
    )

    dlg = tk.Toplevel(app)
    dlg.title("设置")
    dlg.transient(app)
    dlg.grab_set()
    dlg.resizable(False, False)

    frame = ttk.Frame(dlg, padding=16)
    frame.grid(row=0, column=0, sticky="nsew")
    frame.columnconfigure(1, weight=1)

    ttk.Label(frame, text="我方颜色").grid(row=0, column=0, sticky="w", pady=4)
    ttk.Combobox(
        frame,
        textvariable=app.own_color_var,
        values=("white", "black"),
        state="readonly",
        width=14,
    ).grid(row=0, column=1, sticky="ew", pady=4, padx=(8, 0))

    ttk.Label(frame, text="线程数").grid(row=1, column=0, sticky="w", pady=4)
    thread_spin = ttk.Spinbox(
        frame,
        from_=1,
        to=max(1, (os.cpu_count() or 1) * 2),
        textvariable=app.thread_count_var,
        width=14,
        command=app.on_engine_settings_changed,
    )
    thread_spin.grid(row=1, column=1, sticky="ew", pady=4, padx=(8, 0))
    thread_spin.bind("<FocusOut>", lambda _event: app.on_engine_settings_changed())

    ttk.Label(frame, text="置换表 (MB)").grid(row=2, column=0, sticky="w", pady=4)
    hash_box = ttk.Combobox(
        frame,
        textvariable=app.hash_mb_var,
        values=("32", "64", "128", "256", "512"),
        state="readonly",
        width=14,
    )
    hash_box.grid(row=2, column=1, sticky="ew", pady=4, padx=(8, 0))
    hash_box.bind("<<ComboboxSelected>>", lambda _event: app.on_engine_settings_changed())

    ttk.Label(frame, text="选点范围").grid(row=3, column=0, sticky="w", pady=4)
    range_box = ttk.Combobox(
        frame,
        textvariable=app.candidate_range_var,
        values=tuple(CANDIDATE_RANGES.keys()),
        state="readonly",
        width=14,
    )
    range_box.grid(row=3, column=1, sticky="ew", pady=4, padx=(8, 0))
    range_box.bind("<<ComboboxSelected>>", lambda _event: app.on_engine_settings_changed())

    ttk.Label(frame, text="落子方式").grid(row=4, column=0, sticky="w", pady=4)
    click_mode_box = ttk.Combobox(
        frame,
        textvariable=app.click_mode_display_var,
        values=CLICK_MODE_DISPLAY_VALUES,
        state="readonly",
        width=24,
    )
    click_mode_box.grid(row=4, column=1, sticky="ew", pady=4, padx=(8, 0))
    click_mode_box.bind(
        "<<ComboboxSelected>>",
        lambda _event: app.click_mode_var.set(_click_mode_key(app.click_mode_display_var.get())),
    )

    ttk.Label(frame, text="思考模式").grid(row=5, column=0, sticky="w", pady=4)
    think_mode_box = ttk.Combobox(
        frame,
        textvariable=app.think_mode_display_var,
        values=THINK_MODE_DISPLAY_VALUES,
        state="readonly",
        width=24,
    )
    think_mode_box.grid(row=5, column=1, sticky="ew", pady=4, padx=(8, 0))
    think_mode_box.bind(
        "<<ComboboxSelected>>",
        lambda _event: app.think_mode_var.set(
            THINK_MODE_KEYS_BY_LABEL.get(app.think_mode_display_var.get(), DEFAULT_THINK_MODE)
        ),
    )

    ttk.Checkbutton(
        frame,
        text="显示检测叠加结果",
        variable=app.show_result,
        command=app.refresh_preview,
    ).grid(row=6, column=0, columnspan=2, sticky="w", pady=(8, 4))

    ttk.Checkbutton(
        frame,
        text="自动落子（需先框选）",
        variable=app.auto_play_enabled_var,
        command=app.on_auto_play_changed,
    ).grid(row=7, column=0, columnspan=2, sticky="w", pady=4)

    ttk.Button(frame, text="键鼠输入自检", command=app._run_input_probe_clicked).grid(
        row=8, column=0, columnspan=2, sticky="ew", pady=(8, 4)
    )

    ttk.Button(frame, text="关闭", command=dlg.destroy).grid(
        row=9, column=0, columnspan=2, pady=(12, 0)
    )

    app.update_idletasks()
    x = app.winfo_x() + (app.winfo_width() // 2) - (dlg.winfo_reqwidth() // 2)
    y = app.winfo_y() + (app.winfo_height() // 2) - (dlg.winfo_reqheight() // 2)
    dlg.geometry(f"+{x}+{y}")
