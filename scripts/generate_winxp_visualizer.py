#!/usr/bin/env python3
"""
Windows XP style audio-frequency music video generator.

Renders a nostalgic "Windows XP desktop + Windows Media Player" scene where a
classic LED-style spectrum analyzer (and a scrolling oscilloscope line) react
in real time to the frequency content of an input track, and encodes the
result together with the original audio into an .mp4 file using ffmpeg.

Usage:
    python3 generate_winxp_visualizer.py <input_audio> <output_mp4> [--seconds N]
"""

import argparse
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

WIDTH, HEIGHT = 1280, 720
FPS = 30
ANALYSIS_SR = 44100          # sample rate used for spectral analysis
N_FFT = 4096                 # analysis window size
N_BARS = 56                  # number of spectrum analyzer bars
FREQ_MIN, FREQ_MAX = 40.0, 16000.0

TASKBAR_H = 34
WIN_X, WIN_Y = 70, 46
WIN_W, WIN_H = WIDTH - 2 * WIN_X, HEIGHT - TASKBAR_H - WIN_Y - 24
TITLE_H = 28
MENU_H = 22
CTRLBAR_H = 58
STATUS_H = 22

FONT_DIR = "/usr/share/fonts/truetype/dejavu"


def load_font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"{FONT_DIR}/{name}", size)


FONT_TITLE = load_font(13, bold=True)
FONT_MENU = load_font(12)
FONT_UI = load_font(12)
FONT_UI_BOLD = load_font(12, bold=True)
FONT_SMALL = load_font(11)
FONT_CLOCK = load_font(12)
FONT_START = load_font(15, bold=True)
FONT_BIG = load_font(15, bold=True)


# --------------------------------------------------------------------------
# Small drawing helpers
# --------------------------------------------------------------------------

def lerp(a, b, t):
    return a + (b - a) * t


def lerp_color(c1, c2, t):
    return tuple(int(lerp(c1[i], c2[i], t)) for i in range(3))


def vgradient(draw, box, top_color, bottom_color):
    x0, y0, x1, y1 = box
    h = max(1, y1 - y0)
    for i in range(h):
        t = i / h
        draw.line([(x0, y0 + i), (x1, y0 + i)], fill=lerp_color(top_color, bottom_color, t))


def hgradient(draw, box, left_color, right_color):
    x0, y0, x1, y1 = box
    w = max(1, x1 - x0)
    for i in range(w):
        t = i / w
        draw.line([(x0 + i, y0), (x0 + i, y1)], fill=lerp_color(left_color, right_color, t))


def rounded_rect(draw, box, radius, fill=None, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def bevel_rect(draw, box, light, dark, fill=None):
    """A classic Win32 sunken/raised 3D border rectangle."""
    x0, y0, x1, y1 = box
    if fill is not None:
        draw.rectangle(box, fill=fill)
    draw.line([(x0, y0), (x1, y0)], fill=light)
    draw.line([(x0, y0), (x0, y1)], fill=light)
    draw.line([(x1, y0), (x1, y1)], fill=dark)
    draw.line([(x0, y1), (x1, y1)], fill=dark)


# --------------------------------------------------------------------------
# "JANKO!" wordmark logo -- a hand-inked graffiti-marker tag, drawn
# procedurally so it can be baked cheaply into the static XP chrome and
# reused (as a desktop icon, title-bar monogram, and status-bar watermark).
# --------------------------------------------------------------------------

def _jitter_text_mask(size, text, font, n_strokes=10, jitter=2.0, seed=3):
    """Render text several times with tiny random offsets to fake a rough,
    hand-inked marker stroke, returning a single-channel coverage mask."""
    rnd = random.Random(seed)
    mask = Image.new("L", size, 0)
    for _ in range(n_strokes):
        dx, dy = rnd.uniform(-jitter, jitter), rnd.uniform(-jitter, jitter)
        stroke = Image.new("L", size, 0)
        ImageDraw.Draw(stroke).text((dx, dy), text, font=font, fill=255)
        mask = Image.composite(Image.new("L", size, 255), mask,
                                stroke.point(lambda p: 255 if p > 90 else 0))
    return mask


def _spike(draw, base, tip, base_w, fill):
    """A thin pointed 'nail head' accent, like a marker flick, tapering
    from `base` (wide) to `tip` (a point)."""
    dx, dy = tip[0] - base[0], tip[1] - base[1]
    length = math.hypot(dx, dy) or 1.0
    px, py = -dy / length, dx / length
    p1 = (base[0] + px * base_w / 2, base[1] + py * base_w / 2)
    p2 = (base[0] - px * base_w / 2, base[1] - py * base_w / 2)
    draw.polygon([tip, p1, p2], fill=fill)


def render_janko_logo(width=560, height=220, fg=(20, 20, 20), seed=3):
    """Recreates the 'JANKO!' hand-tagged marker wordmark: bold slanted
    letters with rough inked edges, spiky accent flicks off the ascenders,
    and a hand-drawn exclamation mark -- returned as an RGBA cutout."""
    font = ImageFont.truetype(f"{FONT_DIR}/DejaVuSans-Bold.ttf", 150)
    size = (width, height)
    mask = _jitter_text_mask(size, "JANKO", font, n_strokes=10, jitter=2.0, seed=seed)

    shear = -0.22
    mask = mask.transform(size, Image.AFFINE,
                           (1, shear, -shear * height * 0.5, 0, 1, 0),
                           resample=Image.BICUBIC)

    img = Image.new("RGBA", size, (0, 0, 0, 0))
    img.paste(Image.new("RGB", size, fg), (0, 0), mask)
    draw = ImageDraw.Draw(img)

    bbox = img.getbbox() or (0, 0, width, height)
    x0, y0, x1, y1 = bbox

    rnd = random.Random(seed + 1)
    for frac in (0.08, 0.60, 0.76):
        bx = x0 + (x1 - x0) * frac + rnd.uniform(-3, 3)
        base = (bx, y0 + rnd.uniform(6, 12))
        tip = (bx + rnd.uniform(-14, 4), y0 - rnd.uniform(22, 32))
        _spike(draw, base, tip, base_w=9, fill=fg)

    # trailing hand-inked exclamation mark
    ex_x = x1 + 16
    ex_top = y0 + 6
    ex_bottom = y0 + (y1 - y0) * 0.62
    for dx in (-2, -1, 0, 1, 2):
        draw.line([(ex_x + dx, ex_top), (ex_x + dx * 1.4, ex_bottom)], fill=fg, width=14)
    dot_cy = y1 - 10
    draw.ellipse((ex_x - 9, dot_cy - 9, ex_x + 9, dot_cy + 9), fill=fg)

    return img.crop((max(0, x0 - 12), max(0, y0 - 40), min(width, ex_x + 26), min(height, y1 + 10)))


def draw_desktop_icon(img, logo_rgba, x, y, label="JANKO!"):
    """A classic XP desktop shortcut: a small white 'photo' thumbnail tile
    (with a folded corner, like Explorer's image-preview icons) showing the
    logo, plus a shadowed white text label underneath."""
    frame_w, frame_h = 52, 40
    plate = Image.new("RGBA", (frame_w, frame_h), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(plate)
    pdraw.rectangle((0, 0, frame_w - 1, frame_h - 1), fill=(252, 252, 250, 255),
                     outline=(120, 120, 120, 255))
    pdraw.polygon([(frame_w - 15, 0), (frame_w - 1, 0), (frame_w - 1, 14)], fill=(224, 224, 220, 255))
    pdraw.line([(frame_w - 15, 0), (frame_w - 1, 14)], fill=(150, 150, 150, 255))

    inner_w, inner_h = frame_w - 10, frame_h - 10
    ratio = logo_rgba.width / logo_rgba.height
    box_ratio = inner_w / inner_h
    if ratio > box_ratio:
        w, h = inner_w, max(1, int(inner_w / ratio))
    else:
        h, w = inner_h, max(1, int(inner_h * ratio))
    mini = logo_rgba.resize((w, h), Image.LANCZOS)
    plate.paste(mini, (4 + (inner_w - w) // 2, 5 + (inner_h - h) // 2), mini)

    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rectangle((x + 3, y + 3, x + frame_w + 3, y + frame_h + 3), fill=(0, 0, 0, 70))
    shadow = shadow.filter(ImageFilter.GaussianBlur(3))
    tmp = Image.alpha_composite(img.convert("RGBA"), shadow)
    tmp.paste(plate, (x, y), plate)
    img.paste(tmp.convert("RGB"), (0, 0))

    d = ImageDraw.Draw(img)
    tw = d.textlength(label, font=FONT_SMALL)
    lx = x + frame_w // 2 - int(tw) // 2
    ly = y + frame_h + 5
    d.text((lx + 1, ly + 1), label, font=FONT_SMALL, fill=(0, 0, 0))
    d.text((lx, ly), label, font=FONT_SMALL, fill=(255, 255, 255))


# --------------------------------------------------------------------------
# Static background: "Bliss"-inspired Windows XP desktop wallpaper
# --------------------------------------------------------------------------

def render_desktop_background(logo_rgba=None):
    img = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    sky_top = (43, 96, 210)
    sky_horizon = (170, 214, 250)
    vgradient(draw, (0, 0, WIDTH, HEIGHT - TASKBAR_H - 130), sky_top, sky_horizon)

    # Sun glow
    glow = Image.new("L", (WIDTH, HEIGHT), 0)
    gdraw = ImageDraw.Draw(glow)
    gdraw.ellipse((WIDTH - 340, -60, WIDTH - 40, 240), fill=140)
    glow = glow.filter(ImageFilter.GaussianBlur(60))
    white = Image.new("RGB", (WIDTH, HEIGHT), (255, 255, 240))
    img = Image.composite(white, img, glow)
    draw = ImageDraw.Draw(img)

    # Clouds
    def cloud(cx, cy, scale, alpha):
        cimg = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        cdraw = ImageDraw.Draw(cimg)
        puffs = [(-60, 10, 70), (-20, -10, 55), (30, 5, 65), (70, 15, 45), (0, 20, 80)]
        for dx, dy, r in puffs:
            r = int(r * scale)
            cdraw.ellipse((cx + dx * scale - r, cy + dy * scale - r,
                           cx + dx * scale + r, cy + dy * scale + r), fill=(255, 255, 255, alpha))
        cimg = cimg.filter(ImageFilter.GaussianBlur(4))
        return cimg

    for cx, cy, s, a in [(220, 130, 1.0, 235), (760, 90, 0.7, 210),
                         (980, 190, 0.55, 200), (430, 200, 0.5, 190),
                         (120, 230, 0.4, 170)]:
        img = Image.alpha_composite(img.convert("RGBA"), cloud(cx, cy, s, a)).convert("RGB")

    draw = ImageDraw.Draw(img)

    # Rolling green hill (classic "Bliss" silhouette) drawn as a smooth polygon
    horizon = HEIGHT - TASKBAR_H - 150
    pts = []
    n = 40
    for i in range(n + 1):
        x = i / n * WIDTH
        # Smooth rolling curve made of overlapping sine terms
        y = (horizon
             + 60 * math.sin(i / n * math.pi * 1.3 + 0.4)
             + 26 * math.sin(i / n * math.pi * 3.1 + 1.5)
             + 90)
        pts.append((x, y))
    poly = [(0, HEIGHT - TASKBAR_H)] + pts + [(WIDTH, HEIGHT - TASKBAR_H)]

    hill_mask = Image.new("L", (WIDTH, HEIGHT), 0)
    ImageDraw.Draw(hill_mask).polygon(poly, fill=255)

    hill_grad = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
    hgd = ImageDraw.Draw(hill_grad)
    vgradient(hgd, (0, int(min(p[1] for p in pts)) - 10, WIDTH, HEIGHT - TASKBAR_H),
              (60, 168, 60), (20, 96, 28))
    img = Image.composite(hill_grad, img, hill_mask)

    # a lighter highlight band near the ridge line for extra depth
    draw = ImageDraw.Draw(img)
    highlight_pts = [(x, y - 4) for x, y in pts]
    draw.line(highlight_pts, fill=(140, 216, 96), width=6, joint="curve")

    img = img.convert("RGB")

    # Desktop shortcut icon for the track, in the strip left of the player
    # window -- exactly where "My Computer" / "Recycle Bin" icons would sit
    # on a real XP desktop.
    if logo_rgba is not None:
        draw_desktop_icon(img, logo_rgba, x=10, y=18, label="JANKO!")

    return img


# --------------------------------------------------------------------------
# Static taskbar (Luna theme) -- clock area left blank, drawn per-frame
# --------------------------------------------------------------------------

def render_taskbar(desktop_img):
    img = desktop_img.copy()
    draw = ImageDraw.Draw(img)
    y0 = HEIGHT - TASKBAR_H

    vgradient(draw, (0, y0, WIDTH, y0 + 4), (30, 92, 222), (60, 130, 246))
    vgradient(draw, (0, y0 + 4, WIDTH, HEIGHT), (30, 110, 232), (16, 60, 178))
    draw.line([(0, y0), (WIDTH, y0)], fill=(150, 200, 250))

    # Start button
    sb = (4, y0 + 3, 118, HEIGHT - 3)
    rounded_rect(draw, sb, 10, fill=(60, 170, 40))
    vgradient(draw, (sb[0] + 3, sb[1] + 3, sb[2] - 3, sb[1] + int((sb[3] - sb[1]) * 0.55)),
              (140, 230, 100), (70, 180, 50))
    rounded_rect(draw, sb, 10, outline=(20, 90, 15), width=1)
    # little 4-pane "windows flag" glyph
    fx, fy = sb[0] + 12, y0 + 10
    flag_colors = [(240, 90, 70), (140, 210, 70), (70, 140, 235), (250, 200, 40)]
    for i, col in enumerate(flag_colors):
        gx = fx + (i % 2) * 8
        gy = fy + (i // 2) * 8
        draw.rectangle((gx, gy, gx + 6, gy + 6), fill=col)
    draw.text((sb[0] + 34, y0 + 8), "start", font=FONT_START, fill=(255, 255, 255))

    # divider
    draw.line([(124, y0 + 5), (124, HEIGHT - 5)], fill=(20, 70, 160))
    draw.line([(126, y0 + 5), (126, HEIGHT - 5)], fill=(90, 160, 230))

    # active taskbar button for the player
    btn = (134, y0 + 4, 430, HEIGHT - 4)
    rounded_rect(draw, btn, 4, fill=(20, 78, 190), outline=(150, 200, 250), width=1)
    draw.rectangle((btn[0] + 4, btn[1] + 4, btn[0] + 16, btn[3] - 4), fill=(230, 230, 40))
    draw.polygon([(btn[0] + 7, btn[1] + 7), (btn[0] + 7, btn[3] - 7), (btn[0] + 14, (btn[1] + btn[3]) // 2)],
                 fill=(30, 90, 20))
    draw.text((btn[0] + 22, y0 + 10), "Windows Media Player", font=FONT_UI, fill=(255, 255, 255))

    # system tray pill (clock area reserved, drawn later per-frame)
    tray = (WIDTH - 150, y0 + 5, WIDTH - 4, HEIGHT - 5)
    rounded_rect(draw, tray, 8, fill=(18, 70, 168), outline=(90, 150, 224), width=1)
    # small tray icons
    for i, col in enumerate([(230, 230, 230), (255, 215, 90), (170, 220, 255)]):
        ix = WIDTH - 148 + i * 16
        draw.ellipse((ix, y0 + 12, ix + 10, y0 + 22), fill=col)

    return img


def draw_clock(img, seconds_elapsed):
    draw = ImageDraw.Draw(img)
    y0 = HEIGHT - TASKBAR_H
    # A ticking demo clock: starts at 3:14 PM, advances fast for visual life.
    total_minutes = 3 * 60 + 14 + seconds_elapsed / 4.0
    hh = int((total_minutes // 60) % 12)
    hh = 12 if hh == 0 else hh
    mm = int(total_minutes % 60)
    txt = f"{hh}:{mm:02d} PM"
    draw.text((WIDTH - 108, y0 + 10), txt, font=FONT_CLOCK, fill=(255, 255, 255))


# --------------------------------------------------------------------------
# Static Windows Media Player window chrome
# --------------------------------------------------------------------------

def render_window_chrome(base_with_taskbar, track_title, track_info, logo_rgba=None):
    img = base_with_taskbar.copy()
    draw = ImageDraw.Draw(img)

    x0, y0 = WIN_X, WIN_Y
    x1, y1 = WIN_X + WIN_W, WIN_Y + WIN_H

    # drop shadow
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle((x0 + 8, y0 + 10, x1 + 8, y1 + 10), radius=10, fill=(0, 0, 0, 90))
    shadow = shadow.filter(ImageFilter.GaussianBlur(10))
    img = Image.alpha_composite(img.convert("RGBA"), shadow).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Outer window silver border
    rounded_rect(draw, (x0 - 3, y0 - 3, x1 + 3, y1 + 3), 10, fill=(214, 219, 230))
    rounded_rect(draw, (x0 - 3, y0 - 3, x1 + 3, y1 + 3), 10, outline=(70, 90, 140), width=1)

    # Title bar (Luna blue gradient) with rounded top corners
    title_box = (x0, y0, x1, y0 + TITLE_H)
    title_grad = Image.new("RGB", (x1 - x0, TITLE_H))
    tg = ImageDraw.Draw(title_grad)
    for i in range(x1 - x0):
        t = i / (x1 - x0)
        c = lerp_color((10, 60, 200), (110, 170, 250), min(1.0, t * 1.3))
        tg.line([(i, 0), (i, TITLE_H)], fill=c)
    mask = Image.new("L", (x1 - x0, TITLE_H), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, x1 - x0, TITLE_H + 12), radius=8, fill=255)
    img.paste(title_grad, (x0, y0), mask)
    draw = ImageDraw.Draw(img)

    # title bar icon: a small monogram chip cut from the JANKO! wordmark,
    # standing in for the usual generic app icon.
    icx, icy = x0 + 6, y0 + 4
    chip = (icx, icy, icx + 20, icy + 20)
    rounded_rect(draw, chip, 3, fill=(255, 255, 255), outline=(200, 200, 200), width=1)
    if logo_rgba is not None:
        mono = logo_rgba.crop((0, 0, int(logo_rgba.width * 0.155), logo_rgba.height))
        mono = mono.crop(mono.getbbox() or (0, 0, mono.width, mono.height))
        mono.thumbnail((16, 16), Image.LANCZOS)
        img.paste(mono, (icx + (20 - mono.width) // 2, icy + (20 - mono.height) // 2), mono)
        draw = ImageDraw.Draw(img)
    else:
        draw.ellipse((icx + 2, icy + 2, icx + 18, icy + 18), fill=(255, 140, 0))
    draw.text((x0 + 32, y0 + 6), f"Windows Media Player  -  {track_title}", font=FONT_TITLE, fill=(255, 255, 255))

    # window control buttons
    btn_w, btn_h, gap = 24, 18, 3
    bx = x1 - 6
    by = y0 + 5
    def ctrl_button(cx0, glyph, fill):
        box = (cx0, by, cx0 + btn_w, by + btn_h)
        rounded_rect(draw, box, 3, fill=fill, outline=(255, 255, 255), width=1)
        cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        if glyph == "min":
            draw.line([(cx - 5, cy + 4), (cx + 5, cy + 4)], fill=(255, 255, 255), width=2)
        elif glyph == "max":
            draw.rectangle((cx - 5, cy - 5, cx + 5, cy + 5), outline=(255, 255, 255), width=1)
        elif glyph == "close":
            draw.line([(cx - 5, cy - 5), (cx + 5, cy + 5)], fill=(255, 255, 255), width=2)
            draw.line([(cx - 5, cy + 5), (cx + 5, cy - 5)], fill=(255, 255, 255), width=2)
        return box

    bx -= btn_w
    ctrl_button(bx, "close", (232, 60, 50))
    bx -= (btn_w + gap)
    ctrl_button(bx, "max", (60, 110, 210))
    bx -= (btn_w + gap)
    ctrl_button(bx, "min", (60, 110, 210))

    # Menu bar
    menu_box = (x0, y0 + TITLE_H, x1, y0 + TITLE_H + MENU_H)
    draw.rectangle(menu_box, fill=(236, 233, 216))
    draw.line([(x0, menu_box[3] - 1), (x1, menu_box[3] - 1)], fill=(180, 180, 165))
    mx = x0 + 10
    for label in ["File", "View", "Play", "Tools", "Help"]:
        draw.text((mx, y0 + TITLE_H + 4), label, font=FONT_MENU, fill=(30, 30, 30))
        mx += draw.textlength(label, font=FONT_MENU) + 18

    # Body background (classic silver XP window body)
    body_box = (x0, menu_box[3], x1, y1 - STATUS_H - CTRLBAR_H)
    draw.rectangle(body_box, fill=(214, 219, 230))

    # Visualization pane (sunken bevel, black interior)
    pad = 14
    viz_box = (x0 + pad, body_box[1] + pad, x1 - pad, body_box[3] - pad)
    bevel_rect(draw, viz_box, light=(120, 128, 150), dark=(250, 250, 255), fill=(4, 6, 10))
    inner = (viz_box[0] + 2, viz_box[1] + 2, viz_box[2] - 2, viz_box[3] - 2)
    draw.rectangle(inner, outline=(0, 0, 0))

    # thin header label inside viz pane
    draw.text((inner[0] + 6, inner[1] + 4), "Now Playing", font=FONT_SMALL, fill=(0, 170, 60))
    draw.text((inner[2] - 150, inner[1] + 4), track_info, font=FONT_SMALL, fill=(0, 140, 200))

    # Control bar (play/prev/next/volume + seek groove background)
    ctrl_box = (x0, body_box[3], x1, y1 - STATUS_H)
    draw.rectangle(ctrl_box, fill=(214, 219, 230))
    draw.line([(x0, ctrl_box[1]), (x1, ctrl_box[1])], fill=(160, 165, 180))

    groove = (x0 + pad, ctrl_box[1] + 10, x1 - pad, ctrl_box[1] + 16)
    bevel_rect(draw, groove, light=(150, 150, 160), dark=(255, 255, 255), fill=(150, 155, 170))

    # Transport buttons
    def player_button(cx, cy, r, glyph):
        box = (cx - r, cy - r, cx + r, cy + r)
        rounded_rect(draw, box, 6, fill=(224, 228, 238), outline=(120, 128, 150), width=1)
        draw.ellipse((box[0] + 2, box[1] + 2, box[2] - 2, box[1] + (box[3] - box[1]) // 2), outline=None)
        col = (40, 60, 110)
        if glyph == "play":
            draw.polygon([(cx - 4, cy - 7), (cx - 4, cy + 7), (cx + 7, cy)], fill=col)
        elif glyph == "prev":
            draw.polygon([(cx + 5, cy - 7), (cx + 5, cy + 7), (cx - 6, cy)], fill=col)
            draw.rectangle((cx - 8, cy - 7, cx - 6, cy + 7), fill=col)
        elif glyph == "next":
            draw.polygon([(cx - 5, cy - 7), (cx - 5, cy + 7), (cx + 6, cy)], fill=col)
            draw.rectangle((cx + 6, cy - 7, cx + 8, cy + 7), fill=col)
        elif glyph == "vol":
            draw.polygon([(cx - 8, cy - 4), (cx - 3, cy - 4), (cx + 4, cy - 9), (cx + 4, cy + 9), (cx - 3, cy + 4), (cx - 8, cy + 4)], fill=col)

    cy = ctrl_box[1] + 34
    player_button(x0 + pad + 16, cy, 14, "prev")
    player_button(x0 + pad + 50, cy, 16, "play")
    player_button(x0 + pad + 84, cy, 14, "next")
    player_button(x1 - pad - 20, cy, 14, "vol")
    # small volume slider groove
    vgroove = (x1 - pad - 96, cy - 3, x1 - pad - 40, cy + 3)
    bevel_rect(draw, vgroove, light=(150, 150, 160), dark=(255, 255, 255), fill=(170, 175, 190))
    draw.ellipse((x1 - pad - 70, cy - 6, x1 - pad - 60, cy + 6), fill=(224, 228, 238), outline=(90, 100, 130))

    # Status bar
    status_box = (x0, y1 - STATUS_H, x1, y1)
    draw.rectangle(status_box, fill=(224, 228, 238))
    draw.line([(x0, status_box[1]), (x1, status_box[1])], fill=(160, 165, 180))
    draw.text((x0 + 8, status_box[1] + 3), "Windows Media Player is playing a local file.", font=FONT_SMALL, fill=(40, 40, 40))

    # faint "skin by" logo watermark, bottom-right of the status bar --
    # the kind of small brand credit real OEM/skinned WMP builds carried.
    if logo_rgba is not None:
        wm = logo_rgba.copy()
        wm.thumbnail((78, STATUS_H - 6), Image.LANCZOS)
        alpha = wm.getchannel("A").point(lambda a: int(a * 0.4))
        wm.putalpha(alpha)
        wx = x1 - pad - wm.width
        wy = status_box[1] + (STATUS_H - wm.height) // 2
        img.paste(wm, (wx, wy), wm)
        draw = ImageDraw.Draw(img)

    meta = {
        "viz_box": inner,
        "groove": groove,
        "cy_seek": (groove[1] + groove[3]) // 2,
        "time_pos": (x0 + pad, status_box[1] - 16),
    }
    return img, meta


# --------------------------------------------------------------------------
# Audio decoding + spectral analysis
# --------------------------------------------------------------------------

def decode_audio(path, sr):
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-f", "f32le", "-ac", "1", "-ar", str(sr), "-acodec", "pcm_f32le", "-",
    ]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def probe_duration(path):
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", str(path)]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    return float(out.strip())


def band_edges(n_bars, f_min, f_max):
    log_min, log_max = math.log10(f_min), math.log10(f_max)
    edges = np.logspace(log_min, log_max, n_bars + 1)
    return edges


class SpectrumAnalyzer:
    def __init__(self, samples, sr, n_fft, n_bars, fps):
        self.samples = samples
        self.sr = sr
        self.n_fft = n_fft
        self.n_bars = n_bars
        self.fps = fps
        self.window = np.hanning(n_fft).astype(np.float32)
        self.freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        edges = band_edges(n_bars, FREQ_MIN, min(FREQ_MAX, sr / 2 - 1))
        self.bin_ranges = []
        for i in range(n_bars):
            lo = np.searchsorted(self.freqs, edges[i], side="left")
            hi = np.searchsorted(self.freqs, edges[i + 1], side="left")
            if hi <= lo:
                hi = lo + 1
            self.bin_ranges.append((lo, min(hi, len(self.freqs))))
        self.smoothed = np.zeros(n_bars, dtype=np.float32)
        self.peaks = np.zeros(n_bars, dtype=np.float32)

    def frame_window(self, t):
        center = int(t * self.sr)
        half = self.n_fft // 2
        start = center - half
        end = start + self.n_fft
        n = len(self.samples)
        if start < 0 or end > n:
            buf = np.zeros(self.n_fft, dtype=np.float32)
            s0, s1 = max(0, start), min(n, end)
            d0 = s0 - start
            buf[d0:d0 + (s1 - s0)] = self.samples[s0:s1]
            return buf
        return self.samples[start:end]

    def analyze(self, t):
        chunk = self.frame_window(t) * self.window
        spec = np.abs(np.fft.rfft(chunk))
        bands = np.empty(self.n_bars, dtype=np.float32)
        for i, (lo, hi) in enumerate(self.bin_ranges):
            bands[i] = spec[lo:hi].max() if hi > lo else 0.0
        db = 20.0 * np.log10(bands + 1e-6)
        db_min, db_max = -46.0, 34.0
        norm = np.clip((db - db_min) / (db_max - db_min), 0.0, 1.0)
        # a touch of loudness compensation so highs aren't invisible
        norm = norm ** 0.85

        attack, decay = 0.72, 0.14
        rising = norm > self.smoothed
        self.smoothed = np.where(rising,
                                  self.smoothed + (norm - self.smoothed) * attack,
                                  self.smoothed + (norm - self.smoothed) * decay)

        peak_decay = 0.985
        self.peaks = np.maximum(self.peaks * peak_decay, self.smoothed)
        return self.smoothed.copy(), self.peaks.copy()

    def waveform_slice(self, t, n_points=180, span=0.09):
        center = int(t * self.sr)
        half = int(self.sr * span / 2)
        start, end = center - half, center + half
        n = len(self.samples)
        s0, s1 = max(0, start), min(n, end)
        seg = self.samples[s0:s1]
        if len(seg) == 0:
            return np.zeros(n_points, dtype=np.float32)
        idx = np.linspace(0, len(seg) - 1, n_points).astype(np.int32)
        return seg[idx]


# --------------------------------------------------------------------------
# LED-style gradient bar texture
# --------------------------------------------------------------------------

def make_led_column(height, width, seg_h=7, gap=2):
    col = Image.new("RGB", (width, height))
    px = col.load()
    green, yellow, red = (40, 230, 70), (245, 225, 40), (240, 60, 50)
    for y in range(height):
        frac_from_bottom = (height - 1 - y) / max(1, height - 1)
        if frac_from_bottom < 0.65:
            t = frac_from_bottom / 0.65
            color = lerp_color(green, yellow, t)
        else:
            t = (frac_from_bottom - 0.65) / 0.35
            color = lerp_color(yellow, red, t)
        y_from_bottom = height - 1 - y
        in_gap = (y_from_bottom % seg_h) >= (seg_h - gap)
        if in_gap:
            color = tuple(int(c * 0.22) for c in color)
        for x in range(width):
            px[x, y] = color
    return col


# --------------------------------------------------------------------------
# Frame rendering
# --------------------------------------------------------------------------

class Renderer:
    def __init__(self, chrome_img, meta, track_title, track_info, total_seconds):
        self.chrome_img = chrome_img
        self.meta = meta
        self.viz_box = meta["viz_box"]
        vb = self.viz_box
        self.pane_w = vb[2] - vb[0]
        self.pane_h = vb[3] - vb[1]
        self.total_seconds = total_seconds

        margin = 4
        usable_w = self.pane_w - 2 * margin
        self.bar_gap = 2
        self.bar_w = max(2, (usable_w - (N_BARS - 1) * self.bar_gap) // N_BARS)
        total_bars_w = N_BARS * self.bar_w + (N_BARS - 1) * self.bar_gap
        self.bars_x0 = vb[0] + margin + (usable_w - total_bars_w) // 2
        self.scope_top = vb[1] + 18
        self.scope_h = 26
        self.bars_area_top = self.scope_top + self.scope_h + 6
        self.bars_area_bottom = vb[3] - 4
        self.bars_area_h = self.bars_area_bottom - self.bars_area_top

        self.led_col = make_led_column(self.bars_area_h, self.bar_w)

    def render(self, t, bands, peaks, waveform):
        img = self.chrome_img.copy()
        draw = ImageDraw.Draw(img)
        vb = self.viz_box

        # subtle scanline grid inside the viz pane
        for gy in range(vb[1] + 2, vb[3] - 2, 6):
            draw.line([(vb[0] + 2, gy), (vb[2] - 2, gy)], fill=(0, 26, 8))

        # oscilloscope waveform line
        n = len(waveform)
        pts = []
        cx0 = self.bars_x0
        cx1 = self.bars_x0 + N_BARS * self.bar_w + (N_BARS - 1) * self.bar_gap
        for i in range(n):
            x = lerp(cx0, cx1, i / (n - 1))
            y = self.scope_top + self.scope_h / 2 - waveform[i] * self.scope_h * 3.2
            y = max(self.scope_top, min(self.scope_top + self.scope_h, y))
            pts.append((x, y))
        if len(pts) > 1:
            draw.line(pts, fill=(70, 220, 255), width=2, joint="curve")

        # spectrum bars from the pre-rendered LED gradient column
        for i in range(N_BARS):
            h = int(bands[i] * self.bars_area_h)
            h = max(1, min(self.bars_area_h, h))
            x = self.bars_x0 + i * (self.bar_w + self.bar_gap)
            if h > 0:
                crop = self.led_col.crop((0, self.bars_area_h - h, self.bar_w, self.bars_area_h))
                img.paste(crop, (x, self.bars_area_bottom - h))
            # peak cap
            ph = int(peaks[i] * self.bars_area_h)
            ph = max(0, min(self.bars_area_h - 1, ph))
            py = self.bars_area_bottom - ph
            draw.line([(x, py), (x + self.bar_w - 1, py)], fill=(255, 255, 255))

        # progress / seek bar + elapsed time
        groove = self.meta["groove"]
        frac = min(1.0, t / self.total_seconds)
        fill_x1 = int(lerp(groove[0], groove[2], frac))
        if fill_x1 > groove[0] + 1:
            draw.rectangle((groove[0] + 1, groove[1] + 1, fill_x1, groove[3] - 1), fill=(70, 150, 235))
        thumb_cx = fill_x1
        thumb_cy = (groove[1] + groove[3]) // 2
        draw.ellipse((thumb_cx - 6, thumb_cy - 7, thumb_cx + 6, thumb_cy + 7),
                     fill=(224, 228, 238), outline=(70, 90, 140))

        elapsed = time.strftime("%M:%S", time.gmtime(t))
        total = time.strftime("%M:%S", time.gmtime(self.total_seconds))
        tp = self.meta["time_pos"]
        draw.text(tp, f"{elapsed} / {total}", font=FONT_SMALL, fill=(30, 30, 30))

        draw_clock(img, t)

        return img


# --------------------------------------------------------------------------
# Track title formatting
# --------------------------------------------------------------------------

def format_title(path):
    stem = Path(path).stem
    stem = stem.lstrip("!")
    parts = stem.split("@")
    name_part = parts[0]
    artist = parts[1] if len(parts) > 1 else ""
    bpm = ""
    if "BPM" in name_part.upper():
        segs = name_part.split("_")
        segs2 = []
        for s in segs:
            if "bpm" in s.lower():
                bpm = s
            else:
                segs2.append(s)
        name_part = "_".join(segs2)
    if name_part.upper().startswith("REV1"):
        name_part = name_part.split("_", 1)[-1]
    title = name_part.replace("_", " ").strip().title()
    info_bits = []
    if bpm:
        info_bits.append(bpm.upper())
    if artist:
        info_bits.append(artist.strip())
    info = " \u00b7 ".join(info_bits) if info_bits else "Windows Media Player"
    return title, info


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_audio")
    parser.add_argument("output_mp4")
    parser.add_argument("--seconds", type=float, default=None, help="Render only the first N seconds (for quick tests)")
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--crf", type=int, default=24)
    args = parser.parse_args()

    audio_path = Path(args.input_audio)
    out_path = Path(args.output_mp4)

    duration = probe_duration(audio_path)
    render_seconds = args.seconds if args.seconds is not None else duration
    render_seconds = min(render_seconds, duration)
    total_frames = int(render_seconds * args.fps)

    print(f"Decoding audio for analysis ({duration:.1f}s track)...", flush=True)
    samples = decode_audio(audio_path, ANALYSIS_SR)

    title, info = format_title(audio_path)
    print(f"Track: {title} ({info})", flush=True)

    print("Rendering static desktop / taskbar / player chrome...", flush=True)
    logo = render_janko_logo()
    desktop = render_desktop_background(logo)
    with_taskbar = render_taskbar(desktop)
    chrome, meta = render_window_chrome(with_taskbar, title, info, logo)

    analyzer = SpectrumAnalyzer(samples, ANALYSIS_SR, N_FFT, N_BARS, args.fps)
    renderer = Renderer(chrome, meta, title, info, duration)

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(args.fps), "-i", "-",
        "-i", str(audio_path),
        "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart",
        "-shortest",
        str(out_path),
    ]
    print("Launching ffmpeg encoder:", " ".join(ffmpeg_cmd), flush=True)
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    t0 = time.time()
    try:
        for frame_idx in range(total_frames):
            t = frame_idx / args.fps
            bands, peaks = analyzer.analyze(t)
            waveform = analyzer.waveform_slice(t)
            frame = renderer.render(t, bands, peaks, waveform)
            proc.stdin.write(frame.tobytes())

            if frame_idx % (args.fps * 5) == 0:
                elapsed = time.time() - t0
                fps_actual = (frame_idx + 1) / elapsed if elapsed > 0 else 0
                print(f"  frame {frame_idx}/{total_frames}  t={t:6.1f}s  "
                      f"render_fps={fps_actual:5.1f}", flush=True)
    finally:
        proc.stdin.close()
        proc.wait()

    elapsed = time.time() - t0
    print(f"Done. Rendered {total_frames} frames in {elapsed:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
