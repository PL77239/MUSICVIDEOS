#!/usr/bin/env python3
"""
Shared 'JANKO!' wordmark logo asset, used by both video generators in this
repo (the Windows XP visualizer and the 3D Earth ring loop).

The logo is drawn procedurally (a hand-inked graffiti-marker tag: bold
slanted letters with rough edges, spiky accent flicks off the ascenders,
and a hand-drawn exclamation mark) rather than loaded from a bitmap, so it
renders crisply at any size and needs no external asset file.
"""

import math
import random

from PIL import Image, ImageDraw, ImageFont

FONT_DIR = "/usr/share/fonts/truetype/dejavu"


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


def draw_desktop_icon(img, logo_rgba, x, y, label="JANKO!", font=None):
    """A classic XP desktop shortcut: a small white 'photo' thumbnail tile
    (with a folded corner, like Explorer's image-preview icons) showing the
    logo, plus a shadowed white text label underneath."""
    from PIL import ImageFilter

    if font is None:
        font = ImageFont.truetype(f"{FONT_DIR}/DejaVuSans.ttf", 11)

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
    tw = d.textlength(label, font=font)
    lx = x + frame_w // 2 - int(tw) // 2
    ly = y + frame_h + 5
    d.text((lx + 1, ly + 1), label, font=font, fill=(0, 0, 0))
    d.text((lx, ly), label, font=font, fill=(255, 255, 255))
