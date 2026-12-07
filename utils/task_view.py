"""Tkinter live task-view window for follow-camera frames."""

import threading
import tkinter as tk
from tkinter import font as tkfont

import numpy as np
from PIL import Image, ImageTk

_W, _H = 960, 960


def run_task_view(
    task_name: str,
    frame_source,
    done_event: threading.Event,
    poll_ms: int = 10,
):
    """Show a live follow-camera window until done_event is set.

    frame_source must expose `_latest_frame` as an RGB numpy array.
    Returns the Tk root so Q&A can reuse the same window.
    """
    root = tk.Tk()
    root.title("Robot Task View")
    root.configure(bg="#1e1e1e")
    root.geometry(f"{_W}x{_H + 70}")
    root.resizable(True, True)

    title_font = tkfont.Font(family="Helvetica", size=12, weight="bold")
    title_lbl = tk.Label(
        root,
        text=f"Task Execution: {task_name}",
        bg="#1e1e1e",
        fg="#64b5f6",
        font=title_font,
        anchor="w",
    )
    title_lbl.pack(fill="x", padx=12, pady=(8, 4))

    image_lbl = tk.Label(root, bg="#000000")
    image_lbl.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    blank = np.zeros((_H, _W, 3), dtype=np.uint8)
    photo = ImageTk.PhotoImage(Image.fromarray(blank))
    image_lbl.configure(image=photo)
    image_lbl.image = photo

    def _update():
        if done_event.is_set():
            title_lbl.configure(text="Task complete — preparing Q&A...", fg="#81c784")
            image_lbl.configure(image="", bg="#1e1e1e")
            root.quit()
            return

        frame = getattr(frame_source, "_latest_frame", None)
        if frame is not None:
            arr = np.asarray(frame, dtype=np.uint8)
            if arr.ndim == 3 and arr.shape[2] == 3:
                if arr.shape[0] != _H or arr.shape[1] != _W:
                    arr = np.array(Image.fromarray(arr).resize((_W, _H), Image.BILINEAR))
                img = ImageTk.PhotoImage(Image.fromarray(arr))
                image_lbl.configure(image=img)
                image_lbl.image = img

        root.after(poll_ms, _update)

    root.after(1, _update)
    root.mainloop()
    return root
