"""
Interactive Tkinter GUI for live handwritten character recognition.
Compares Pure-NumPy MLP and CNN side-by-side in real time on EMNIST Balanced (47 classes).

Run with:
    python main.py --mode app
    python -m src.app
"""

import base64
import ctypes
import os
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np

# Allow running `python src/app.py` directly as well as via `main.py`
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.cnn.model import CNN
from src.cnn.train import SAVE_PATH as CNN_WEIGHTS_PATH
from src.data_loader import load_mapping
from src.mlp.model import forward_prop as mlp_forward_prop
from src.mlp.train import PARAM_NAMES as MLP_PARAM_NAMES
from src.mlp.train import SAVE_PATH as MLP_WEIGHTS_PATH
from src.preprocess import MAPPING_PATH, MERGED_CASE

# Theme palette (Modern Slate + Royal Blue for CNN + Violet for MLP)
BG_APP = "#F1F5F9"
BG_HEADER = "#0F172A"
BG_CARD = "#FFFFFF"
BORDER_CARD = "#CBD5E1"
TEXT_MAIN = "#0F172A"
TEXT_MUTED = "#64748B"
TEXT_SUBTLE = "#94A3B8"

CNN_ACCENT = "#2563EB"
CNN_ACCENT_DARK = "#1D4ED8"
CNN_SOFT_BG = "#EFF6FF"
CNN_BAR_SECOND = "#60A5FA"

MLP_ACCENT = "#7C3AED"
MLP_ACCENT_DARK = "#6D28D9"
MLP_SOFT_BG = "#F5F3FF"
MLP_BAR_SECOND = "#A78BFA"

BAR_TRACK = "#E2E8F0"
BAR_OTHER = "#94A3B8"

TOP_K = 8
READY_TEXT = "Ready — Draw one character"


def enable_windows_hidpi():
    """Enable crisp font/canvas rendering on Windows HiDPI screens (e.g. 2.8K / 4K laptops)."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def display_char_label(ch):
    """Format class character clearly, noting EMNIST Balanced merged upper/lower pairs."""
    if ch in MERGED_CASE:
        return f"{ch} / {ch.lower()}"
    return ch


def raster_to_emnist(gray_ink):
    """
    Convert a white-on-black uint8 grayscale image to an EMNIST-framed (28, 28) float32 array in [0, 1].
    Crops to ink bounding box, preserves aspect ratio in a 24x24 box with 2px border, and softens edges.
    """
    if gray_ink is None or gray_ink.size == 0 or int(gray_ink.max()) < 20:
        return None

    _, mask = cv2.threshold(gray_ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None

    cleaned = np.where(mask > 0, gray_ink, 0).astype(np.uint8)
    crop = cleaned[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    side = max(h, w)

    square = np.zeros((side, side), dtype=np.uint8)
    top, left = (side - h) // 2, (side - w) // 2
    square[top:top + h, left:left + w] = crop

    sigma = max(side / 42.0, 0.5)
    square = cv2.GaussianBlur(square, (0, 0), sigma)
    small = cv2.resize(square, (24, 24), interpolation=cv2.INTER_AREA)

    out = np.zeros((28, 28), dtype=np.float32)
    out[2:26, 2:26] = small.astype(np.float32)
    peak = float(out.max())
    if peak > 0:
        out /= peak
    return out


def strokes_to_emnist(strokes):
    """
    Render vector pen strokes onto a canonical 256x256 canvas with EMNIST-matched pen thickness (~2.6px at 28x28)
    before framing into (28, 28). Makes tiny and huge mouse drawings equally recognizable.
    """
    valid = [s for s in strokes if len(s) > 0]
    if not valid:
        return None

    pts = np.concatenate([np.asarray(s, dtype=np.float64) for s in valid], axis=0)
    lo = pts.min(axis=0)
    span = float((pts.max(axis=0) - lo).max())
    if span < 4.0:
        return None

    scale = min(192.0 / max(span, 1.0), 4.0)
    rendered_w = (pts[:, 0].max() - lo[0]) * scale
    rendered_h = (pts[:, 1].max() - lo[1]) * scale
    offset_x = (256.0 - rendered_w) / 2.0
    offset_y = (256.0 - rendered_h) / 2.0

    buf = np.zeros((256, 256), dtype=np.uint8)
    pen_width = 24
    for s in valid:
        arr = np.asarray(s, dtype=np.float64)
        mapped = np.column_stack([
            (arr[:, 0] - lo[0]) * scale + offset_x,
            (arr[:, 1] - lo[1]) * scale + offset_y,
        ])
        ip = [tuple(p) for p in np.round(mapped).astype(int).tolist()]
        cv2.circle(buf, ip[0], pen_width // 2, 255, -1, cv2.LINE_AA)
        for a, b in zip(ip, ip[1:]):
            cv2.line(buf, a, b, 255, pen_width, cv2.LINE_AA)

    return raster_to_emnist(buf)


def array_to_photoimage(img_uint8, width, height, nearest=True):
    """Encode a uint8 grayscale image to a Tkinter PhotoImage via OpenCV PNG (no Pillow required)."""
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    resized = cv2.resize(img_uint8, (width, height), interpolation=interp)
    ok, encoded = cv2.imencode(".png", resized)
    if not ok:
        return None
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return tk.PhotoImage(data=b64)


class ModelPredictor:
    """Loads trained NumPy weights for both MLP and CNN and runs fast single-sample inference."""

    def __init__(self):
        self.mapping = load_mapping(MAPPING_PATH)
        self.mlp_params = None
        self.mlp_error = None
        self.cnn_model = None
        self.cnn_error = None
        self._load_models()

    def _load_models(self):
        if os.path.exists(CNN_WEIGHTS_PATH):
            try:
                self.cnn_model = CNN.load(CNN_WEIGHTS_PATH)
            except Exception as exc:
                self.cnn_error = str(exc)
        else:
            self.cnn_error = f"Missing checkpoint: {os.path.basename(CNN_WEIGHTS_PATH)}"

        if os.path.exists(MLP_WEIGHTS_PATH):
            try:
                data = np.load(MLP_WEIGHTS_PATH)
                self.mlp_params = [data[k].astype(np.float32) for k in MLP_PARAM_NAMES]
            except Exception as exc:
                self.mlp_error = str(exc)
        else:
            self.mlp_error = f"Missing checkpoint: {os.path.basename(MLP_WEIGHTS_PATH)}"

    def predict_cnn(self, img28):
        if self.cnn_model is None:
            return None, 0.0
        t0 = time.perf_counter()
        probs = self.cnn_model.forward(img28.reshape(1, 784), training=False)[0].astype(np.float64)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return probs, dt_ms

    def predict_mlp(self, img28):
        if self.mlp_params is None:
            return None, 0.0
        t0 = time.perf_counter()
        _, _, _, a2 = mlp_forward_prop(*self.mlp_params, img28.reshape(784, 1))
        probs = a2[:, 0].astype(np.float64)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return probs, dt_ms


class ModelResultCard:
    """Reusable UI card displaying one model's top prediction, confidence, latency, and Top-K probability bars."""

    def __init__(self, parent, px, title, subtitle, accent, accent_dark, soft_bg, bar_second, error_msg=None):
        self.px = px
        self.accent = accent
        self.accent_dark = accent_dark
        self.soft_bg = soft_bg
        self.bar_second = bar_second
        self.error_msg = error_msg

        self.outer = tk.Frame(parent, bg=BG_CARD, highlightbackground=BORDER_CARD, highlightthickness=1)

        # Top colored accent strip
        tk.Frame(self.outer, bg=accent, height=px(5)).pack(fill="x")

        body = tk.Frame(self.outer, bg=BG_CARD, padx=px(16), pady=px(12))
        body.pack(fill="both", expand=True)

        # Header row
        hdr = tk.Frame(body, bg=BG_CARD)
        hdr.pack(fill="x")
        tk.Label(hdr, text=title, font=("Segoe UI", 13, "bold"), fg=TEXT_MAIN, bg=BG_CARD).pack(side="left")
        self.time_lbl = tk.Label(
            hdr, text="— ms", font=("Consolas", 9), fg=TEXT_MUTED, bg="#F8FAFC", padx=px(6), pady=px(2)
        )
        self.time_lbl.pack(side="right")

        tk.Label(body, text=subtitle, font=("Segoe UI", 9), fg=TEXT_MUTED, bg=BG_CARD, anchor="w").pack(
            fill="x", pady=(px(2), px(10))
        )

        # Hero prediction box
        hero = tk.Frame(
            body, bg=soft_bg, highlightbackground=accent, highlightthickness=1, padx=px(14), pady=px(10)
        )
        hero.pack(fill="x")

        left_hero = tk.Frame(hero, bg=soft_bg)
        left_hero.pack(side="left", fill="y")
        tk.Label(left_hero, text="PREDICTION", font=("Segoe UI", 8, "bold"), fg=accent_dark, bg=soft_bg).pack(
            anchor="w"
        )
        self.big_char_lbl = tk.Label(
            left_hero, text="—", font=("Consolas", 34, "bold"), fg=accent_dark, bg=soft_bg
        )
        self.big_char_lbl.pack(anchor="w", pady=(px(1), 0))
        self.meta_lbl = tk.Label(
            left_hero,
            text=error_msg if error_msg else "Draw a character to see its prediction",
            font=("Segoe UI", 9),
            fg="#DC2626" if error_msg else TEXT_MUTED,
            bg=soft_bg,
        )
        self.meta_lbl.pack(anchor="w")

        right_hero = tk.Frame(hero, bg=soft_bg)
        right_hero.pack(side="right", anchor="center")
        tk.Label(right_hero, text="CONFIDENCE", font=("Segoe UI", 8, "bold"), fg=TEXT_MUTED, bg=soft_bg).pack(
            anchor="e"
        )
        self.conf_lbl = tk.Label(
            right_hero, text="0.0%", font=("Segoe UI", 22, "bold"), fg=accent_dark, bg=soft_bg
        )
        self.conf_lbl.pack(anchor="e", pady=(px(4), 0))

        # Probability bars section
        tk.Label(
            body,
            text=f"Top {TOP_K} class probabilities",
            font=("Segoe UI", 9, "bold"),
            fg=TEXT_MAIN,
            bg=BG_CARD,
            anchor="w",
        ).pack(fill="x", pady=(px(12), px(6)))

        self.bars_canvas = tk.Canvas(
            body,
            width=px(275),
            height=px(248),
            bg=BG_CARD,
            highlightthickness=0,
        )
        self.bars_canvas.pack(fill="both", expand=True)
        self.bars_canvas.bind("<Configure>", lambda _e: self._redraw_last())

        self._last_items = None
        self.reset()

    def reset(self):
        self._last_items = None
        self.big_char_lbl.config(text="—")
        self.conf_lbl.config(text="0.0%")
        self.time_lbl.config(text="— ms")
        if self.error_msg:
            self.meta_lbl.config(text=self.error_msg, fg="#DC2626")
        else:
            self.meta_lbl.config(text="Waiting for a drawing…", fg=TEXT_MUTED)
        self._draw_empty_bars()

    def update_prediction(self, probs, mapping, dt_ms):
        if probs is None:
            self.reset()
            return

        order = np.argsort(probs)[::-1][:TOP_K]
        top_idx = int(order[0])
        top_ch = mapping[top_idx]
        top_prob = float(probs[top_idx])

        self.big_char_lbl.config(text=display_char_label(top_ch))
        self.conf_lbl.config(text=f"{top_prob * 100:.1f}%")
        self.time_lbl.config(text=f"{dt_ms:.2f} ms")
        merged_note = " (merged letter case)" if top_ch in MERGED_CASE else ""
        self.meta_lbl.config(
            text=f"Class #{top_idx}  •  ASCII {ord(top_ch)}{merged_note}",
            fg=TEXT_MUTED,
        )

        self._last_items = [(display_char_label(mapping[int(i)]), float(probs[int(i)])) for i in order]
        self._redraw_last()

    def _draw_empty_bars(self):
        c = self.bars_canvas
        c.delete("all")
        px = self.px
        w = max(int(c.winfo_width()), px(260))
        row_h = px(30)
        for r in range(TOP_K):
            y = r * row_h + px(4)
            c.create_text(px(4), y + px(10), text=f"#{r + 1}", anchor="w", font=("Consolas", 9), fill=TEXT_SUBTLE)
            bar_x0, bar_x1 = px(68), w - px(62)
            c.create_rectangle(bar_x0, y + px(4), bar_x1, y + px(17), fill=BAR_TRACK, width=0)
            c.create_text(w - px(4), y + px(10), text="0.0%", anchor="e", font=("Consolas", 9), fill=TEXT_SUBTLE)

    def _redraw_last(self):
        if not self._last_items:
            self._draw_empty_bars()
            return

        c = self.bars_canvas
        c.delete("all")
        px = self.px
        w = max(int(c.winfo_width()), px(260))
        h = max(int(c.winfo_height()), px(240))
        row_h = max(px(28), min(px(33), h // TOP_K))

        label_x = px(4)
        bar_x0 = px(66)
        bar_x1 = max(bar_x0 + px(80), w - px(64))
        bar_max_w = bar_x1 - bar_x0

        for r, (ch_label, prob) in enumerate(self._last_items):
            y = r * row_h + px(3)
            is_top = r == 0
            font_lbl = ("Consolas", 10, "bold") if is_top else ("Consolas", 10)
            fg_lbl = self.accent_dark if is_top else TEXT_MAIN

            c.create_text(label_x, y + px(10), text=ch_label, anchor="w", font=font_lbl, fill=fg_lbl)
            c.create_rectangle(bar_x0, y + px(3), bar_x1, y + px(17), fill=BAR_TRACK, width=0)

            fill_w = int(round(bar_max_w * max(0.0, min(1.0, prob))))
            if fill_w > 0:
                if is_top:
                    bar_color = self.accent
                elif prob >= 0.10:
                    bar_color = self.bar_second
                else:
                    bar_color = BAR_OTHER
                c.create_rectangle(bar_x0, y + px(3), bar_x0 + max(fill_w, px(3)), y + px(17), fill=bar_color, width=0)

            pct_text = f"{prob * 100:.2f}%" if prob >= 0.001 else "<0.1%"
            c.create_text(
                w - px(4),
                y + px(10),
                text=pct_text,
                anchor="e",
                font=("Consolas", 9, "bold" if is_top else "normal"),
                fill=fg_lbl if is_top else TEXT_MUTED,
            )


class HandwritingRecognitionApp:
    """Main Tkinter window connecting the interactive drawing canvas with live MLP & CNN inference."""

    def __init__(self, root):
        self.root = root
        self.predictor = ModelPredictor()

        # Compute clean DPI scale capped to screen dimensions so nothing ever overflows
        dpi = float(root.winfo_fpixels("1i"))
        scr_w, scr_h = root.winfo_screenwidth(), root.winfo_screenheight()
        base_w, base_h = 1060, 690
        self.scale = max(1.0, min(dpi / 96.0, (scr_w * 0.92) / base_w, (scr_h * 0.88) / base_h))

        self.canvas_size = self.px(340)
        self.preview_size = self.px(88)
        self.brush_var = tk.IntVar(value=20)
        self.normalize_stroke_var = tk.BooleanVar(value=True)

        self.strokes = []
        self.used_eraser = False
        self.loaded_external = False
        self.ink = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
        self.pending_job = None
        self.preview_photo = None
        self._last_pt = None

        self._setup_window()
        self._build_ui()
        self._draw_canvas_guides()
        self._update_preview(None)
        self._fit_and_center_window(base_w, base_h)

    def px(self, value):
        return int(round(value * self.scale))

    def _setup_window(self):
        self.root.title("EMNIST Handwritten Recognition — MLP vs CNN Live Demo")
        self.root.configure(bg=BG_APP)

    def _fit_and_center_window(self, base_w, base_h):
        self.root.update_idletasks()
        scr_w, scr_h = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        req_w = self.root.winfo_reqwidth() + self.px(16)
        req_h = self.root.winfo_reqheight() + self.px(12)
        win_w = min(max(self.px(base_w), req_w), int(scr_w * 0.95))
        win_h = min(max(self.px(base_h), req_h), int(scr_h * 0.90))
        pos_x = max(0, (scr_w - win_w) // 2)
        pos_y = max(0, (scr_h - win_h) // 2 - self.px(15))
        self.root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.root.minsize(min(win_w, self.px(980)), min(win_h, self.px(640)))

    def _build_ui(self):
        px = self.px

        # 1. Top Dark Header
        header = tk.Frame(self.root, bg=BG_HEADER, padx=px(22), pady=px(13))
        header.pack(fill="x")

        title_box = tk.Frame(header, bg=BG_HEADER)
        title_box.pack(side="left")
        tk.Label(
            title_box,
            text="EMNIST Handwritten Character Recognition",
            font=("Segoe UI", 14, "bold"),
            fg="#F8FAFC",
            bg=BG_HEADER,
        ).pack(anchor="w")
        tk.Label(
            title_box,
            text="Draw a character to compare CNN and MLP predictions across 47 classes.",
            font=("Segoe UI", 9),
            fg=TEXT_SUBTLE,
            bg=BG_HEADER,
        ).pack(anchor="w", pady=(px(2), 0))

        self.badge_lbl = tk.Label(
            header,
            text=READY_TEXT,
            font=("Segoe UI", 10, "bold"),
            fg="#E2E8F0",
            bg="#1E293B",
            padx=px(14),
            pady=px(7),
        )
        self.badge_lbl.pack(side="right", anchor="center")

        # 2. Main 2-Column Content Container
        content = tk.Frame(self.root, bg=BG_APP, padx=px(18), pady=px(14))
        content.pack(fill="both", expand=True)

        # ---- Left Column: Drawing Pad + Controls + 28x28 Preview ----
        left_card = tk.Frame(
            content, bg=BG_CARD, highlightbackground=BORDER_CARD, highlightthickness=1, padx=px(16), pady=px(14)
        )
        left_card.pack(side="left", fill="y", padx=(0, px(14)))

        pad_hdr = tk.Frame(left_card, bg=BG_CARD)
        pad_hdr.pack(fill="x", pady=(0, px(8)))
        tk.Label(pad_hdr, text="Drawing canvas", font=("Segoe UI", 12, "bold"), fg=TEXT_MAIN, bg=BG_CARD).pack(
            side="left"
        )
        tk.Label(
            pad_hdr,
            text="Left drag to draw  •  Right drag to erase",
            font=("Segoe UI", 9),
            fg=TEXT_MUTED,
            bg=BG_CARD,
        ).pack(side="right")

        canvas_frame = tk.Frame(left_card, bg="#CBD5E1", padx=2, pady=2)
        canvas_frame.pack()
        self.draw_canvas = tk.Canvas(
            canvas_frame,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="#FFFFFF",
            highlightthickness=0,
            cursor="pencil",
        )
        self.draw_canvas.pack()

        # Action Buttons
        btn_row = tk.Frame(left_card, bg=BG_CARD)
        btn_row.pack(fill="x", pady=(px(10), px(6)))

        self._make_button(
            btn_row, "Clear (Esc)", self.clear_canvas, bg="#FEE2E2", fg="#B91C1C", active_bg="#FECACA"
        ).pack(side="left", fill="x", expand=True, padx=(0, px(5)))
        self._make_button(
            btn_row, "Undo (Ctrl+Z)", self.undo_stroke, bg="#F1F5F9", fg="#334155", active_bg="#E2E8F0"
        ).pack(side="left", fill="x", expand=True, padx=px(5))
        self._make_button(
            btn_row, "Open image…", self.open_image_file, bg="#E0E7FF", fg="#1E40AF", active_bg="#C7D2FE"
        ).pack(side="left", fill="x", expand=True, padx=(px(5), 0))

        # Brush & Stroke Normalization Settings
        opt_row = tk.Frame(left_card, bg=BG_CARD)
        opt_row.pack(fill="x", pady=(px(2), px(8)))

        tk.Label(opt_row, text="Stroke width", font=("Segoe UI", 9), fg=TEXT_MUTED, bg=BG_CARD).pack(side="left")
        brush_scale = tk.Scale(
            opt_row,
            from_=10,
            to=36,
            orient="horizontal",
            variable=self.brush_var,
            showvalue=False,
            length=px(95),
            bg=BG_CARD,
            highlightthickness=0,
            troughcolor="#E2E8F0",
            command=lambda _v: self._schedule_predict(),
        )
        brush_scale.pack(side="left", padx=(px(4), px(10)))

        norm_chk = tk.Checkbutton(
            opt_row,
            text="Normalize stroke width",
            variable=self.normalize_stroke_var,
            command=self.run_prediction,
            font=("Segoe UI", 9),
            fg=TEXT_MAIN,
            bg=BG_CARD,
            activebackground=BG_CARD,
            selectcolor="#FFFFFF",
            cursor="hand2",
        )
        norm_chk.pack(side="right")

        # 28x28 Model Input Preview Box
        preview_box = tk.Frame(
            left_card, bg="#F8FAFC", highlightbackground="#E2E8F0", highlightthickness=1, padx=px(10), pady=px(8)
        )
        preview_box.pack(fill="x", side="bottom")

        self.preview_lbl = tk.Label(
            preview_box,
            bg="#0F172A",
            bd=0,
            highlightbackground="#334155",
            highlightthickness=1,
        )
        self.preview_lbl.pack(side="left", padx=(0, px(10)))

        p_text = tk.Frame(preview_box, bg="#F8FAFC")
        p_text.pack(side="left", fill="both", expand=True)
        tk.Label(
            p_text,
            text="28×28 input to both models",
            font=("Segoe UI", 9, "bold"),
            fg=TEXT_MAIN,
            bg="#F8FAFC",
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            p_text,
            text="The drawing is cropped, centered,\nand smoothed to match EMNIST inputs.\nSome uppercase and lowercase letters\nshare a class.",
            font=("Segoe UI", 8),
            fg=TEXT_MUTED,
            bg="#F8FAFC",
            justify="left",
            anchor="w",
        ).pack(fill="x", pady=(px(3), 0))

        # ---- Right Column: Side-by-Side CNN & MLP Cards ----
        right_area = tk.Frame(content, bg=BG_APP)
        right_area.pack(side="left", fill="both", expand=True)
        right_area.columnconfigure(0, weight=1, uniform="model_col")
        right_area.columnconfigure(1, weight=1, uniform="model_col")
        right_area.rowconfigure(0, weight=1)

        cnn_model = self.predictor.cnn_model
        cnn_subtitle = "Conv2D 3×3 + MaxPool"
        if cnn_model is not None:
            conv_layers = cnn_model.config.get("conv_layers", 2)
            cnn_subtitle = f"{conv_layers} convolution layers (3×3), max pooling"

        self.cnn_card = ModelResultCard(
            right_area,
            px=self.px,
            title="CNN  (Convolutional)",
            subtitle=cnn_subtitle,
            accent=CNN_ACCENT,
            accent_dark=CNN_ACCENT_DARK,
            soft_bg=CNN_SOFT_BG,
            bar_second=CNN_BAR_SECOND,
            error_msg=self.predictor.cnn_error,
        )
        self.cnn_card.outer.grid(row=0, column=0, sticky="nsew", padx=(0, px(7)))

        self.mlp_card = ModelResultCard(
            right_area,
            px=self.px,
            title="MLP  (Fully connected)",
            subtitle="Dense 784 → 256 → 47",
            accent=MLP_ACCENT,
            accent_dark=MLP_ACCENT_DARK,
            soft_bg=MLP_SOFT_BG,
            bar_second=MLP_BAR_SECOND,
            error_msg=self.predictor.mlp_error,
        )
        self.mlp_card.outer.grid(row=0, column=1, sticky="nsew", padx=(px(7), 0))

        # Mouse & Keyboard Bindings
        self.draw_canvas.bind("<ButtonPress-1>", self._on_pen_down)
        self.draw_canvas.bind("<B1-Motion>", self._on_pen_move)
        self.draw_canvas.bind("<ButtonRelease-1>", lambda _e: self.run_prediction())

        self.draw_canvas.bind("<ButtonPress-3>", self._on_erase_down)
        self.draw_canvas.bind("<B3-Motion>", self._on_erase_move)
        self.draw_canvas.bind("<ButtonRelease-3>", lambda _e: self.run_prediction())

        self.root.bind("<Escape>", lambda _e: self.clear_canvas())
        self.root.bind("<Control-z>", lambda _e: self.undo_stroke())
        self.root.bind("<Control-Z>", lambda _e: self.undo_stroke())

    def _make_button(self, parent, text, command, bg, fg, active_bg):
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            font=("Segoe UI", 9, "bold"),
            bg=bg,
            fg=fg,
            activebackground=active_bg,
            activeforeground=fg,
            relief="flat",
            bd=0,
            pady=self.px(6),
            cursor="hand2",
        )
        btn.bind("<Enter>", lambda _e: btn.config(bg=active_bg))
        btn.bind("<Leave>", lambda _e: btn.config(bg=bg))
        return btn

    def _draw_canvas_guides(self):
        """Subtle crosshair & framing guide so users naturally draw centered characters."""
        s = self.canvas_size
        pad = int(s * 0.12)
        mid = s // 2
        self.draw_canvas.delete("guide")
        self.draw_canvas.create_rectangle(
            pad, pad, s - pad, s - pad, outline="#F1F5F9", width=1, dash=(4, 4), tags="guide"
        )
        self.draw_canvas.create_line(mid, pad, mid, s - pad, fill="#F1F5F9", dash=(4, 6), tags="guide")
        self.draw_canvas.create_line(pad, mid, s - pad, mid, fill="#F1F5F9", dash=(4, 6), tags="guide")
        self.draw_canvas.tag_lower("guide")

    def _brush_px(self):
        return max(6, self.px(int(self.brush_var.get())))

    def _on_pen_down(self, event):
        if self.loaded_external:
            self._clear_state_only()
        x, y = int(event.x), int(event.y)
        b = self._brush_px()
        r = b / 2.0
        self.strokes.append([(x, y)])
        tag = f"stroke_{len(self.strokes)}"
        self.draw_canvas.create_oval(x - r, y - r, x + r, y + r, fill="#0F172A", outline="", tags=("ink", tag))
        cv2.circle(self.ink, (x, y), max(1, b // 2), 255, -1, cv2.LINE_AA)
        self._last_pt = (x, y)
        self._schedule_predict()

    def _on_pen_move(self, event):
        if not self.strokes or self._last_pt is None:
            return
        x, y = int(event.x), int(event.y)
        lx, ly = self._last_pt
        b = self._brush_px()
        self.strokes[-1].append((x, y))
        tag = f"stroke_{len(self.strokes)}"
        self.draw_canvas.create_line(
            lx, ly, x, y, width=b, capstyle="round", joinstyle="round", fill="#0F172A", tags=("ink", tag)
        )
        cv2.line(self.ink, (lx, ly), (x, y), 255, b, cv2.LINE_AA)
        self._last_pt = (x, y)
        self._schedule_predict()

    def _on_erase_down(self, event):
        self.used_eraser = True
        self._last_pt = (int(event.x), int(event.y))
        self._erase_at(int(event.x), int(event.y))
        self._schedule_predict()

    def _on_erase_move(self, event):
        if self._last_pt is None:
            return
        x, y = int(event.x), int(event.y)
        lx, ly = self._last_pt
        eb = int(self._brush_px() * 1.6)
        self.draw_canvas.create_line(lx, ly, x, y, width=eb, capstyle="round", fill="#FFFFFF", tags="ink")
        cv2.line(self.ink, (lx, ly), (x, y), 0, eb, cv2.LINE_AA)
        self._draw_canvas_guides()
        self._last_pt = (x, y)
        self._schedule_predict()

    def _erase_at(self, x, y):
        eb = int(self._brush_px() * 1.6)
        r = eb / 2.0
        self.draw_canvas.create_oval(x - r, y - r, x + r, y + r, fill="#FFFFFF", outline="", tags="ink")
        cv2.circle(self.ink, (x, y), max(1, eb // 2), 0, -1, cv2.LINE_AA)
        self._draw_canvas_guides()

    def undo_stroke(self):
        if self.loaded_external or self.used_eraser:
            self.clear_canvas()
            return
        if not self.strokes:
            return
        tag = f"stroke_{len(self.strokes)}"
        self.draw_canvas.delete(tag)
        self.strokes.pop()

        # Rebuild raster ink buffer from remaining strokes
        self.ink[:] = 0
        b = self._brush_px()
        for pts in self.strokes:
            cv2.circle(self.ink, pts[0], max(1, b // 2), 255, -1, cv2.LINE_AA)
            for p, q in zip(pts, pts[1:]):
                cv2.line(self.ink, p, q, 255, b, cv2.LINE_AA)
        self.run_prediction()

    def _clear_state_only(self):
        self.draw_canvas.delete("ink")
        self.strokes.clear()
        self.used_eraser = False
        self.loaded_external = False
        self.ink[:] = 0
        self._last_pt = None
        self._draw_canvas_guides()

    def clear_canvas(self):
        if self.pending_job is not None:
            self.root.after_cancel(self.pending_job)
            self.pending_job = None
        self._clear_state_only()
        self._update_preview(None)
        self.cnn_card.reset()
        self.mlp_card.reset()
        self.badge_lbl.config(text=READY_TEXT, fg="#E2E8F0", bg="#1E293B")

    def open_image_file(self):
        path = filedialog.askopenfilename(
            title="Open a handwritten character image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            raw = np.fromfile(path, dtype=np.uint8)
            gray = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError("The image format could not be read.")
        except Exception as exc:
            messagebox.showerror("Image error", f"Could not open the image.\n{exc}")
            return

        if float(np.mean(gray)) > 127.0:
            gray = cv2.bitwise_not(gray)

        self._clear_state_only()
        self.loaded_external = True

        # Fit loaded image nicely onto the drawing canvas for visual feedback
        h, w = gray.shape
        scale = (self.canvas_size * 0.76) / max(h, w, 1)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        y0, x0 = (self.canvas_size - nh) // 2, (self.canvas_size - nw) // 2
        self.ink[y0:y0 + nh, x0:x0 + nw] = resized

        # Display inverted (dark ink on white paper) on the drawing canvas
        paper_view = 255 - self.ink
        self._loaded_canvas_photo = array_to_photoimage(paper_view, self.canvas_size, self.canvas_size, nearest=False)
        if self._loaded_canvas_photo is not None:
            self.draw_canvas.create_image(0, 0, image=self._loaded_canvas_photo, anchor="nw", tags="ink")

        self.run_prediction()

    def _schedule_predict(self):
        if self.pending_job is None:
            self.pending_job = self.root.after(45, self.run_prediction)

    def _get_emnist_28x28(self):
        if (
            self.normalize_stroke_var.get()
            and not self.used_eraser
            and not self.loaded_external
            and len(self.strokes) > 0
        ):
            img28 = strokes_to_emnist(self.strokes)
            if img28 is not None:
                return img28
        return raster_to_emnist(self.ink)

    def _update_preview(self, img28):
        if img28 is None:
            blank = np.full((28, 28), 15, dtype=np.uint8)
            self.preview_photo = array_to_photoimage(blank, self.preview_size, self.preview_size, nearest=True)
        else:
            vis = np.clip(img28 * 255.0, 0, 255).astype(np.uint8)
            self.preview_photo = array_to_photoimage(vis, self.preview_size, self.preview_size, nearest=True)
        if self.preview_photo is not None:
            self.preview_lbl.config(image=self.preview_photo)

    def run_prediction(self):
        if self.pending_job is not None:
            self.root.after_cancel(self.pending_job)
            self.pending_job = None

        img28 = self._get_emnist_28x28()
        self._update_preview(img28)

        if img28 is None:
            self.cnn_card.reset()
            self.mlp_card.reset()
            self.badge_lbl.config(text=READY_TEXT, fg="#E2E8F0", bg="#1E293B")
            return

        cnn_probs, cnn_ms = self.predictor.predict_cnn(img28)
        mlp_probs, mlp_ms = self.predictor.predict_mlp(img28)

        self.cnn_card.update_prediction(cnn_probs, self.predictor.mapping, cnn_ms)
        self.mlp_card.update_prediction(mlp_probs, self.predictor.mapping, mlp_ms)

        if cnn_probs is not None and mlp_probs is not None:
            cnn_ch = self.predictor.mapping[int(np.argmax(cnn_probs))]
            mlp_ch = self.predictor.mapping[int(np.argmax(mlp_probs))]
            if cnn_ch == mlp_ch:
                self.badge_lbl.config(
                    text=f"✓ Both models predict {display_char_label(cnn_ch)}",
                    fg="#ECFDF5",
                    bg="#059669",
                )
            else:
                self.badge_lbl.config(
                    text=f"Models disagree  •  CNN {display_char_label(cnn_ch)}  |  MLP {display_char_label(mlp_ch)}",
                    fg="#FFFBEB",
                    bg="#D97706",
                )


def run_app():
    enable_windows_hidpi()
    root = tk.Tk()
    HandwritingRecognitionApp(root)
    root.mainloop()


if __name__ == "__main__":
    run_app()
