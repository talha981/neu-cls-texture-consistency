"""Window for trying a trained model on one image: python app.py"""
import ctypes
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import torch
from PIL import Image, ImageOps, ImageTk

from neu import CLASSES
from neu.predict import load_run, logits
from neu.prepare import read_gray

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "D_s42_19b3c6eb"

BACK, CARD, TEXT, MUTED, ACCENT, TRACK = "#f1f5f9", "#ffffff", "#0f172a", "#64748b", "#2563eb", "#e2e8f0"
WIDTH, BOX, ROW = 420, 250, 23


def title(name):
    return name.replace("_", " ").capitalize()


def sharp():
    """Draw at the screen's real resolution; otherwise Windows stretches the window and blurs it."""
    if sys.platform == "win32":
        ctypes.windll.shcore.SetProcessDpiAwareness(1)


def main():
    model, meta, device = load_run(RUN)
    size = meta["spec"]["train"]["image_size"]

    sharp()
    window = tk.Tk()
    scale = window.winfo_fpixels("1i") / 96  # 1.25 on a display set to 125 %

    def px(value):
        return round(value * scale)

    window.title("Steel surface defect classifier")
    window.configure(bg=BACK, padx=px(20), pady=px(14))
    window.resizable(False, False)
    window.geometry(f"+{px(60)}+{px(10)}")  # near the top, so the whole window fits on a laptop screen

    def label(parent, text, size_pt, colour=TEXT, weight="normal"):
        widget = tk.Label(parent, text=text, bg=parent["bg"], fg=colour, font=("Segoe UI", size_pt, weight))
        widget.pack()
        return widget

    def card():
        frame = tk.Frame(window, bg=CARD, highlightbackground=TRACK, highlightthickness=1, padx=px(12), pady=px(10))
        frame.pack(fill="x", pady=(px(10), 0))
        return frame

    label(window, "Steel surface defect classifier", 15, weight="bold")
    label(window, "ResNet-50, six defect classes", 9, MUTED)

    top = card()
    view = tk.Canvas(top, width=px(BOX), height=px(BOX), bg=BACK, highlightthickness=0)
    view.pack()
    view.create_text(px(BOX) // 2, px(BOX) // 2, text="No image selected", fill=MUTED, font=("Segoe UI", 11))
    name = label(top, "PNG, BMP or JPG", 9, MUTED)

    bottom = card()
    answer = label(bottom, "Result", 17, MUTED, "bold")
    confidence = label(bottom, "Choose an image to classify it", 10, MUTED)
    bars = tk.Canvas(bottom, width=px(WIDTH - 40), height=px(ROW) * len(CLASSES), bg=CARD, highlightthickness=0)
    bars.pack(pady=(px(6), 0))

    def draw(ranked):
        bars.delete("all")
        start, end = px(120), px(WIDTH - 108)
        for i, (cls, p) in enumerate(ranked):
            y = i * px(ROW) + px(ROW) // 2
            colour = ACCENT if i == 0 and p else "#94a3b8"
            bars.create_text(0, y, text=title(cls), anchor="w", fill=TEXT, font=("Segoe UI", 10))
            bars.create_rectangle(start, y - px(5), end, y + px(5), fill=TRACK, width=0)
            if p:
                bars.create_rectangle(start, y - px(5), start + max(2, (end - start) * p), y + px(5), fill=colour, width=0)
            bars.create_text(px(WIDTH - 40), y, text=f"{p:.2%}", anchor="e", fill=TEXT, font=("Segoe UI", 10))

    def choose():
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.bmp *.jpg *.jpeg")])
        if not path:
            return
        try:
            gray = read_gray(Path(path))
        except (SystemExit, OSError, cv2.error):
            messagebox.showerror("Cannot open image", path)
            return
        img = cv2.resize(gray, (size, size), interpolation=cv2.INTER_LINEAR)
        probs = torch.softmax(torch.from_numpy(logits(model, [img], device)), 1)[0].tolist()
        ranked = sorted(zip(CLASSES, probs), key=lambda x: -x[1])
        # shown with its own proportions; the model still receives the square version above
        view.photo = ImageTk.PhotoImage(ImageOps.contain(Image.fromarray(gray), (px(BOX), px(BOX)), Image.Resampling.LANCZOS))
        view.delete("all")
        view.create_image(px(BOX) // 2, px(BOX) // 2, image=view.photo)
        name.config(text=Path(path).name)
        answer.config(text=title(ranked[0][0]), fg=ACCENT)
        confidence.config(text=f"Confidence {ranked[0][1]:.1%}")
        draw(ranked)

    tk.Button(window, text="Choose image", command=choose, bg=ACCENT, fg="white", activebackground="#1d4ed8",
              activeforeground="white", relief="flat", cursor="hand2", font=("Segoe UI", 11, "bold"),
              padx=px(24), pady=px(6)).pack(pady=(px(12), 0))
    label(window, "Always picks one of the six classes, even for images that are not steel.", 8, MUTED).pack(pady=(px(8), 0))
    draw([(c, 0.0) for c in CLASSES])
    window.mainloop()


if __name__ == "__main__":
    main()
