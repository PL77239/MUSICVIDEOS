#!/usr/bin/env python3
"""
Seamless-loop 3D Earth animation with a ring of "JANKO!" logos orbiting the
planet like Saturn's rings.

A shaded, rotating Earth (real NASA day/night/cloud textures, sampled onto a
raytraced-style sphere) sits at the center while copies of the JANKO! logo
are arranged evenly around a tilted ring and revolve around the globe.
Depth-sorted rendering makes the ring correctly pass behind the planet on
one side and in front of it on the other, exactly like a real planetary
ring system.

The animation is a mathematically exact loop: frame 0 and the frame right
after the last rendered frame are 360 degrees apart, so looping the mp4
produces continuous, seamless rotation forever.

Usage:
    python3 generate_earth_ring_loop.py <output_mp4> [--seconds N] [--fps N]
"""

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from janko_logo import render_janko_tag

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

WIDTH, HEIGHT = 1280, 720
FPS = 30
LOOP_SECONDS = 10.0          # one full 360-degree rotation per loop

EARTH_RADIUS = 190           # sphere radius, in pixels
AXIAL_TILT_DEG = 20.0        # both the globe's spin axis and the ring plane

RING_RADIUS = 300
N_LOGOS = 42                 # dense enough that the tags overlap into a
LOGO_WIDTH = 78              # continuous wrapped band, like a label around a jar
RING_SPIN_DIRECTION = -1     # ring revolves opposite to the globe's spin
EARTH_SPIN_DIRECTION = 1

LIGHT_DIR_3D = np.array([-0.55, 0.35, 0.75])
LIGHT_DIR_3D = LIGHT_DIR_3D / np.linalg.norm(LIGHT_DIR_3D)
LIGHT_DIR_2D = (LIGHT_DIR_3D[0], LIGHT_DIR_3D[1])

TEX_DIR = Path(__file__).resolve().parent.parent / "assets" / "textures"

CX, CY = WIDTH // 2, HEIGHT // 2


# --------------------------------------------------------------------------
# Earth sphere: geometry + shading, precomputed once (view never changes),
# only the texture longitude offset changes frame to frame.
# --------------------------------------------------------------------------

def load_earth_textures(light_speck_seed=11):
    """Builds a single 'city lights' texture: the real NASA night-lights map
    with the faint background noise crushed to true black (so only real
    light clusters read as bright), plus procedurally scattered extra
    speckles of light across landmasses -- like the countless small towns
    you see dotting the ground from an airplane window, beyond just the
    handful of major cities the base texture emphasizes."""
    night = np.asarray(Image.open(TEX_DIR / "earth_night_2048.jpg").convert("RGB"), dtype=np.float32) / 255.0
    clouds_a = np.asarray(Image.open(TEX_DIR / "earth_clouds_1024.png").convert("RGBA").split()[-1],
                           dtype=np.float32) / 255.0
    specular = np.asarray(Image.open(TEX_DIR / "earth_specular_2048.jpg").convert("L"), dtype=np.float32) / 255.0

    black_point = 0.05
    night = np.clip(night - black_point, 0, None) / (1 - black_point)
    night = night ** 0.8

    h, w = specular.shape
    land_mask = np.clip(1.0 - specular, 0, 1) ** 1.5

    rnd = np.random.RandomState(light_speck_seed)
    n_candidates = int(h * w * 0.03)
    ys = rnd.randint(0, h, n_candidates)
    xs = rnd.randint(0, w, n_candidates)
    keep = rnd.rand(n_candidates) < land_mask[ys, xs] * 0.6
    ys, xs = ys[keep], xs[keep]
    intensity = rnd.uniform(0.2, 1.0, size=len(ys)) ** 2.2

    speck = np.zeros((h, w), dtype=np.float32)
    speck[ys, xs] = intensity
    speck_img = Image.fromarray((np.clip(speck, 0, 1) * 255).astype(np.uint8), "L")
    speck_img = speck_img.filter(ImageFilter.GaussianBlur(0.45))
    speck = np.asarray(speck_img, dtype=np.float32) / 255.0

    warm_light = np.array([1.0, 0.78, 0.42], dtype=np.float32)
    extra_lights = speck[..., None] * warm_light[None, None, :] * 1.1

    night_lights = np.clip(night * 2.2 + extra_lights, 0, 1)
    return night_lights, clouds_a


def precompute_sphere_geometry(radius, tilt_deg, light_dir):
    """Per-pixel view-space normal, planet-space lat/lon (before spin), and
    the (rotation-independent) diffuse lighting term."""
    ys, xs = np.mgrid[0:2 * radius, 0:2 * radius]
    x = (xs - radius + 0.5) / radius
    y = (ys - radius + 0.5) / radius
    r2 = x * x + y * y
    mask = r2 <= 1.0
    z = np.zeros_like(x)
    z[mask] = np.sqrt(np.clip(1.0 - r2[mask], 0, 1))

    nx, ny, nz = x, -y, z  # screen-space normal: +x right, +y up, +z toward camera

    tilt = math.radians(tilt_deg)
    ct, st = math.cos(tilt), math.sin(tilt)
    px = nx
    py = ny * ct - nz * st
    pz = ny * st + nz * ct

    lat = np.arcsin(np.clip(py, -1, 1))
    lon0 = np.arctan2(px, pz)

    diffuse = nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2]

    return {"mask": mask, "lat": lat, "lon0": lon0, "diffuse": diffuse}


def sample_equirect(tex, lat, lon):
    h, w = tex.shape[0], tex.shape[1]
    u = (lon / (2 * math.pi) + 0.5) % 1.0
    v = np.clip(0.5 - lat / math.pi, 0, 0.999999)
    xi = (u * w).astype(np.int32) % w
    yi = (v * h).astype(np.int32)
    return tex[yi, xi]


def render_sphere(geo, night_lights, clouds_a, rotation):
    """Renders the globe the way you'd see it from an airplane window at
    night: almost entirely dark, with clusters of warm lights scattered
    over the land, a faint cold moonlit haze for a hint of roundness/cloud
    texture, and clouds shown as dim silhouettes blocking the lights below
    them rather than sunlit white puffs."""
    mask = geo["mask"]
    lat = geo["lat"]
    lon = geo["lon0"] + rotation
    lit = np.clip(geo["diffuse"], 0, None)

    night_col = sample_equirect(night_lights, lat, lon)
    cloud_a = sample_equirect(clouds_a[..., None], lat, lon)[..., 0]

    moon_tint = np.array([0.55, 0.65, 0.9], dtype=np.float32)
    ambient_moon = (0.010 + 0.022 * lit)[..., None] * moon_tint

    cloud_shadow = 1 - cloud_a[..., None] * 0.8
    cloud_moonlit = cloud_a[..., None] * (0.012 + 0.03 * lit[..., None]) * moon_tint

    out = night_col * cloud_shadow + ambient_moon + cloud_moonlit
    out = np.clip(out, 0, 1)
    out[~mask] = 0

    img = Image.fromarray((out * 255).astype(np.uint8), "RGB")
    alpha = Image.fromarray((mask * 255).astype(np.uint8), "L")
    return img, alpha


def build_atmosphere_glow(radius, light_dir_2d, pad_ratio=0.22,
                           day_color=(90, 130, 200), night_color=(15, 20, 45)):
    """A soft bluish halo just outside the sphere's silhouette, brighter on
    the sunlit side -- static, since the view never changes."""
    pad = int(radius * pad_ratio)
    size = 2 * (radius + pad)
    c = size / 2
    ys, xs = np.mgrid[0:size, 0:size]
    dx, dy = xs - c + 0.5, ys - c + 0.5
    d = np.sqrt(dx * dx + dy * dy)
    r_norm = d / radius

    outer = np.where(r_norm >= 1.0, np.clip(1.0 - (r_norm - 1.0) / pad_ratio, 0, 1), 0)
    inner = np.where(r_norm < 1.0, np.clip(1.0 - (1.0 - r_norm) / 0.10, 0, 1), 0)
    intensity = np.clip(outer + inner, 0, 1) ** 1.4

    lx, ly = light_dir_2d
    norm = math.hypot(lx, ly) or 1.0
    lx, ly = lx / norm, ly / norm
    facing = (dx * lx + (-dy) * ly) / np.maximum(d, 1e-6)
    day_frac = np.clip(facing * 0.5 + 0.62, 0, 1)

    rgba = np.zeros((size, size, 4), dtype=np.float32)
    for k in range(3):
        rgba[..., k] = night_color[k] + (day_color[k] - night_color[k]) * day_frac
    alpha = intensity * (0.35 + 0.65 * day_frac)

    out = np.zeros((size, size, 4), dtype=np.uint8)
    out[..., :3] = np.clip(rgba[..., :3], 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(alpha * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA"), pad


# --------------------------------------------------------------------------
# Starfield backdrop (static -- guarantees a perfectly seamless loop)
# --------------------------------------------------------------------------

def build_starfield(seed=7, n_stars=320):
    rnd = np.random.RandomState(seed)
    img = Image.new("RGB", (WIDTH, HEIGHT), (2, 3, 10))
    draw = ImageDraw.Draw(img)
    xs = rnd.randint(0, WIDTH, n_stars)
    ys = rnd.randint(0, HEIGHT, n_stars)
    for x, y in zip(xs, ys):
        b = int(rnd.randint(60, 255))
        r = int(rnd.choice([0, 0, 0, 1]))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(b, b, min(255, b + 15)))
    # a couple of soft, larger glowing stars for variety
    glow = Image.new("L", (WIDTH, HEIGHT), 0)
    gdraw = ImageDraw.Draw(glow)
    for _ in range(5):
        x, y = rnd.randint(0, WIDTH), rnd.randint(0, HEIGHT)
        gdraw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=200)
    glow = glow.filter(ImageFilter.GaussianBlur(3))
    white = Image.new("RGB", (WIDTH, HEIGHT), (200, 220, 255))
    img = Image.composite(white, img, glow)
    return img.convert("RGBA")


# --------------------------------------------------------------------------
# Logo ring
# --------------------------------------------------------------------------

def make_logo_sprite(width, glow_color=(255, 170, 40)):
    logo = render_janko_tag()
    ratio = logo.height / logo.width
    h = max(1, int(width * ratio))
    logo = logo.resize((width, h), Image.LANCZOS)

    pad = 10
    sprite = Image.new("RGBA", (width + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    glow_alpha = Image.new("L", sprite.size, 0)
    glow_alpha.paste(logo.split()[-1], (pad, pad))
    glow_alpha = glow_alpha.filter(ImageFilter.GaussianBlur(5))
    glow_layer = Image.new("RGBA", sprite.size, glow_color + (0,))
    glow_layer.putalpha(glow_alpha.point(lambda a: int(a * 0.55)))
    sprite = Image.alpha_composite(sprite, glow_layer)
    sprite.alpha_composite(logo, (pad, pad))
    return sprite


def ring_positions(n, radius, tilt_deg, phase):
    """3D positions (screen-space units) of each logo around the tilted
    ring at rotation angle `phase`."""
    tilt = math.radians(tilt_deg)
    ct, st = math.cos(tilt), math.sin(tilt)
    items = []
    for i in range(n):
        theta = phase + i * 2 * math.pi / n
        x = radius * math.cos(theta)
        z = radius * math.sin(theta)
        y_p = -st * z
        z_p = ct * z
        items.append((x, y_p, z_p))
    return items


def draw_ring_pass(canvas, sprite, positions, radius, only):
    """Paints either the 'back' (behind the globe) or 'front' half of the
    ring, with simple depth-based scale/brightness falloff."""
    for x, y, z in positions:
        if only == "back" and z >= 0:
            continue
        if only == "front" and z < 0:
            continue
        scale = 1.0 + 0.16 * (z / radius)
        bright = 0.5 + 0.5 * float(np.clip((z / radius + 1) / 2, 0, 1))
        sx, sy = CX + x, CY - y
        w = max(4, int(sprite.width * scale))
        h = max(2, int(sprite.height * scale))
        s = sprite.resize((w, h), Image.LANCZOS)
        if bright < 0.999:
            arr = np.asarray(s).astype(np.float32)
            arr[..., :3] *= bright
            s = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
        canvas.alpha_composite(s, (int(sx - w / 2), int(sy - h / 2)))


# --------------------------------------------------------------------------
# Main render loop
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_mp4")
    parser.add_argument("--seconds", type=float, default=LOOP_SECONDS, help="Duration of one full loop/rotation")
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--crf", type=int, default=18)
    args = parser.parse_args()

    out_path = Path(args.output_mp4)
    total_frames = int(round(args.seconds * args.fps))

    print(f"Preparing static layers (Earth geometry, atmosphere, starfield, ring sprite)...", flush=True)
    night_lights, clouds_a = load_earth_textures()
    geo = precompute_sphere_geometry(EARTH_RADIUS, AXIAL_TILT_DEG, LIGHT_DIR_3D)
    glow, pad = build_atmosphere_glow(EARTH_RADIUS, LIGHT_DIR_2D)
    stars = build_starfield()
    sprite = make_logo_sprite(LOGO_WIDTH)

    static_back = stars.copy()
    static_back.alpha_composite(glow, (CX - EARTH_RADIUS - pad, CY - EARTH_RADIUS - pad))

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(args.fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_path),
    ]
    print("Launching ffmpeg encoder:", " ".join(ffmpeg_cmd), flush=True)
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    t0 = time.time()
    try:
        for frame_idx in range(total_frames):
            frac = frame_idx / total_frames  # 0 .. <1, so the loop point never repeats a frame
            angle = frac * 2 * math.pi

            earth_rot = EARTH_SPIN_DIRECTION * angle
            ring_rot = RING_SPIN_DIRECTION * angle

            positions = ring_positions(N_LOGOS, RING_RADIUS, AXIAL_TILT_DEG, ring_rot)

            frame = static_back.copy()
            draw_ring_pass(frame, sprite, positions, RING_RADIUS, only="back")

            sphere_img, sphere_alpha = render_sphere(geo, night_lights, clouds_a, earth_rot)
            frame.paste(sphere_img, (CX - EARTH_RADIUS, CY - EARTH_RADIUS), sphere_alpha)

            draw_ring_pass(frame, sprite, positions, RING_RADIUS, only="front")

            proc.stdin.write(frame.convert("RGB").tobytes())

            if frame_idx % (args.fps * 2) == 0:
                elapsed = time.time() - t0
                fps_actual = (frame_idx + 1) / elapsed if elapsed > 0 else 0
                print(f"  frame {frame_idx}/{total_frames}  render_fps={fps_actual:5.1f}", flush=True)
    finally:
        proc.stdin.close()
        proc.wait()

    elapsed = time.time() - t0
    print(f"Done. Rendered {total_frames} frames ({args.seconds:.1f}s loop) in {elapsed:.1f}s -> {out_path}",
          flush=True)


if __name__ == "__main__":
    main()
