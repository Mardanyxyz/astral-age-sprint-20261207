#!/usr/bin/env python3
"""Astral Age Sprint — video generator.

Builds video.mp4 (vertical 1080x1920, ~45 s, H.264 + AAC) entirely from
original programmatic art: nebula skies, chrome geometry, glowing sigils and
a hooded traveller, rendered with Pillow + numpy, audio synthesised with
numpy. No stock footage, no borrowed art or music, no real people.

Run:  python3 generate_video.py
Out:  video.mp4, audio.wav (intermediate, kept beside the script)
"""
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 720, 1280          # working resolution; ffmpeg upscales to 1080x1920
FPS = 30
DURATION = 45.0           # seconds
N_SHOTS = 8
SHOT_LEN = DURATION / N_SHOTS
N_FRAMES = int(DURATION * FPS)

rng_global = np.random.default_rng(20261207)

# ---------------------------------------------------------------- helpers
XG, YG = np.meshgrid(np.arange(W, dtype=np.float32),
                     np.arange(H, dtype=np.float32))
VIGNETTE = 1.0 - 0.42 * (((XG - W / 2) / (W / 2)) ** 2 +
                         ((YG - H / 2) / (H / 2)) ** 2)
VIGNETTE = np.clip(VIGNETTE, 0.45, 1.0).astype(np.float32)


def clamp_arr(a):
    return np.clip(a, 0, 255).astype(np.uint8)


def add_glow(frame, cx, cy, radius, color, peak=1.0):
    """Additive radial glow, computed on a cropped window for speed."""
    r = int(radius)
    x0, x1 = max(0, int(cx - r)), min(W, int(cx + r))
    y0, y1 = max(0, int(cy - r)), min(H, int(cy + r))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (radius * radius)
    g = np.exp(-d2 * 2.2) * peak
    sub = frame[y0:y1, x0:x1].astype(np.float32)
    for c in range(3):
        sub[:, :, c] += g * color[c]
    frame[y0:y1, x0:x1] = clamp_arr(sub)


def nebula(seed, stops, n_blobs=26, star_count=240):
    """Airbrushed nebula sky. stops: list of (pos, (r,g,b)) gradient stops."""
    rng = np.random.default_rng(seed)
    # smooth colour field from layered gaussian blobs
    field = np.zeros((H, W), dtype=np.float32)
    hue = np.zeros((H, W), dtype=np.float32)
    for _ in range(n_blobs):
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        sx = rng.uniform(90, 320)
        sy = rng.uniform(90, 320)
        amp = rng.uniform(0.25, 1.0)
        field += amp * np.exp(-(((XG - cx) / sx) ** 2 +
                                ((YG - cy) / sy) ** 2))
        hue += rng.uniform(-0.5, 0.5) * np.exp(-(((XG - cx) / sx) ** 2 +
                                                 ((YG - cy) / sy) ** 2))
    # fine grain
    small = rng.random((H // 4, W // 4)).astype(np.float32)
    grain = np.array(Image.fromarray((small * 255).astype(np.uint8))
                     .resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
    field += 0.18 * grain
    field = np.clip(field / field.max(), 0, 1)
    hue = np.clip(hue, -1, 1)
    # gradient colour map
    pos = np.array([s[0] for s in stops], dtype=np.float32)
    cols = np.array([s[1] for s in stops], dtype=np.float32)
    img = np.zeros((H, W, 3), dtype=np.float32)
    for c in range(3):
        img[:, :, c] = np.interp(field, pos, cols[:, c])
    # hue wobble shifts magenta <-> cyan
    img[:, :, 0] = np.clip(img[:, :, 0] + hue * 26, 0, 255)
    img[:, :, 2] = np.clip(img[:, :, 2] - hue * 22, 0, 255)
    # stars
    sx = rng.uniform(0, W, star_count)
    sy = rng.uniform(0, H, star_count)
    sb = rng.power(0.35, star_count)  # many dim, few bright
    for x, y, b in zip(sx, sy, sb):
        ix, iy = int(x), int(y)
        if 0 <= ix < W and 0 <= iy < H:
            v = 120 + 135 * b
            img[iy, ix] = np.clip(img[iy, ix] + v, 0, 255)
            if b > 0.82:  # cross flare on the brightest
                img[max(0, iy - 2):iy + 3, ix] = np.clip(
                    img[max(0, iy - 2):iy + 3, ix] + v * 0.45, 0, 255)
                img[iy, max(0, ix - 2):ix + 3] = np.clip(
                    img[iy, max(0, ix - 2):ix + 3] + v * 0.45, 0, 255)
    img *= VIGNETTE[:, :, None]
    return clamp_arr(img)


def chrome_gradient():
    """Vertical metallic gradient: silver bands with cyan/magenta tint."""
    t = np.linspace(0, 1, H, dtype=np.float32)
    band = (np.sin(t * np.pi * 7.0) * 0.5 + 0.5)
    base = 150 + 105 * band
    grad = np.zeros((H, W, 3), dtype=np.float32)
    grad[:, :, 0] = (base * 0.98)[:, None]
    grad[:, :, 1] = base[:, None]
    grad[:, :, 2] = (base * 1.06)[:, None]
    grad[:, :, 0] += 26 * np.sin(t * np.pi * 3.0)[:, None]
    grad[:, :, 2] += 20 * np.cos(t * np.pi * 5.0)[:, None]
    return np.clip(grad, 0, 255)


CHROME = chrome_gradient()


def apply_mask(frame, mask_img, fill):
    """Composite `fill` (H,W,3 float array) through an L-mode mask image."""
    m = np.asarray(mask_img, dtype=np.float32) / 255.0
    f = frame.astype(np.float32)
    for c in range(3):
        f[:, :, c] = f[:, :, c] * (1 - m) + fill[:, :, c] * m
    return clamp_arr(f)


def draw_sigil(draw, cx, cy, r, rot, color, width=4):
    """Concentric glowing sigil: circles, ticks, inner star polygon."""
    for rr, w in ((r, width), (r * 0.78, 3), (r * 0.45, 3)):
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                     outline=color, width=w)
    n = 24
    for i in range(n):
        a = rot + i * 2 * math.pi / n
        x1 = cx + math.cos(a) * r * 0.86
        y1 = cy + math.sin(a) * r * 0.86
        x2 = cx + math.cos(a) * r * (0.99 if i % 3 == 0 else 0.93)
        y2 = cy + math.sin(a) * r * (0.99 if i % 3 == 0 else 0.93)
        draw.line([x1, y1, x2, y2], fill=color, width=3)
    # inner six-point star
    pts = []
    for i in range(12):
        rr = r * 0.42 if i % 2 == 0 else r * 0.18
        a = rot * 1.7 + i * math.pi / 6
        pts.append((cx + math.cos(a) * rr, cy + math.sin(a) * rr))
    draw.polygon(pts, outline=color, width=3)
    # rune dashes on the middle ring
    for i in range(8):
        a = rot * 0.6 + i * math.pi / 4
        mx, my = cx + math.cos(a) * r * 0.62, cy + math.sin(a) * r * 0.62
        dx, dy = math.cos(a + 1.1), math.sin(a + 1.1)
        draw.line([mx - dx * 10, my - dy * 10, mx + dx * 10, my + dy * 10],
                  fill=color, width=3)


def draw_traveller(draw, cx, base_y, s, bob=0.0, lean=0.0, rim=(110, 240, 255),
                   cloak=(16, 10, 42), staff=True):
    """Stylised hooded traveller. s = figure height in px. Returns head pos."""
    y0 = base_y + bob
    top = y0 - s
    # cloak: tapered robe, wider at the hem
    pts = [(cx - 0.30 * s + lean, top + 0.22 * s),
           (cx - 0.20 * s + lean, top + 0.05 * s),
           (cx + 0.20 * s + lean, top + 0.05 * s),
           (cx + 0.30 * s + lean, top + 0.22 * s),
           (cx + 0.44 * s, y0 - 0.55 * s),
           (cx + 0.60 * s, y0),
           (cx - 0.60 * s, y0),
           (cx - 0.44 * s, y0 - 0.55 * s)]
    draw.polygon(pts, fill=cloak)
    # hood
    hx, hy = cx + lean, top + 0.02 * s
    draw.ellipse([hx - 0.27 * s, hy - 0.27 * s,
                  hx + 0.27 * s, hy + 0.27 * s], fill=cloak)
    # face shadow with two glowing eyes
    draw.ellipse([hx - 0.16 * s, hy - 0.13 * s,
                  hx + 0.16 * s, hy + 0.16 * s], fill=(4, 2, 14))
    for ex in (-0.06, 0.06):
        draw.ellipse([hx + ex * s - 4, hy - 2, hx + ex * s + 4, hy + 6],
                     fill=(140, 250, 255))
    # rim light on the cloak's right edge
    draw.line([(cx + 0.30 * s + lean, top + 0.22 * s),
               (cx + 0.44 * s, y0 - 0.55 * s),
               (cx + 0.60 * s, y0)], fill=rim, width=4)
    draw.arc([hx - 0.27 * s, hy - 0.27 * s, hx + 0.27 * s, hy + 0.27 * s],
             start=-70, end=60, fill=rim, width=4)
    if staff:
        sx0, sy0 = cx + 0.52 * s, y0 - 0.75 * s
        sx1, sy1 = cx + 0.62 * s, top - 0.28 * s
        draw.line([sx0, sy0, sx1, sy1], fill=(200, 190, 220), width=6)
        draw.ellipse([sx1 - 13, sy1 - 13, sx1 + 13, sy1 + 13],
                     fill=(190, 245, 255))
    return hx, hy


def soft_layer(draw_fn, blur=18):
    """Draw on a transparent layer, blur it, return the layer (for glows)."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    draw_fn(d)
    return layer.filter(ImageFilter.GaussianBlur(blur))


# ---------------------------------------------------------------- shots
# Each shot function takes (base, t01) and returns a uint8 (H, W, 3) frame.

def shot1(base, t):
    f = base.copy()
    # ringed planet, slowly rising
    img = Image.fromarray(f)
    d = ImageDraw.Draw(img, "RGBA")
    px, py = int(W * 0.68), int(300 - t * 26)
    pr = 150
    d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(235, 190, 220, 255))
    d.ellipse([px - pr, py - pr, px + pr, py + pr], outline=(255, 230, 240, 255), width=3)
    d.ellipse([px - int(pr * 1.9), py - 26, px + int(pr * 1.9), py + 26],
              outline=(255, 210, 235, 220), width=10)
    d.ellipse([px - int(pr * 1.9), py - 26, px + int(pr * 1.9), py + 26],
              outline=(160, 120, 200, 160), width=3)
    bob = math.sin(t * math.pi * 2) * 5
    draw_traveller(d, W * 0.5, H * 0.86, 430, bob=bob, rim=(255, 170, 220))
    # sigil ring glowing at the traveller's feet
    draw_sigil(d, W * 0.5, H * 0.86, 150 + 8 * math.sin(t * 6), t * 0.25,
               (255, 120, 210, 255), width=4)
    f = np.array(img)
    add_glow(f, px, py, 210, (255, 150, 205), 0.55)
    add_glow(f, W * 0.5, H * 0.86, 190, (255, 110, 200), 0.35 + 0.12 * math.sin(t * 6))
    add_glow(f, W * 0.5 + 120, H * 0.86 - 380, 90, (150, 240, 255), 0.5)
    return f


def shot2(base, t):
    f = base.copy()
    img = Image.fromarray(f)
    d = ImageDraw.Draw(img, "RGBA")
    # twin moons
    for mx, my, mr, col in ((W * 0.24, 210, 52, (240, 240, 255, 255)),
                            (W * 0.76, 150, 34, (255, 220, 235, 255))):
        d.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=col)
    # aurora ribbons: translucent sine bands drifting with t
    for k, col in enumerate(((90, 255, 220, 70), (200, 120, 255, 60),
                             (255, 120, 200, 50))):
        pts = []
        for x in range(0, W + 1, 12):
            y = 330 + k * 70 + 46 * math.sin(x / 130.0 + t * 2.2 + k * 1.7)
            pts.append((x, y))
        d.line(pts, fill=col, width=26, joint="curve")
    # crystal spires: chrome facets
    mask = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask)
    rng = np.random.default_rng(7)
    xs = [60, 170, 300, 430, 560, 660]
    heights = [430, 610, 520, 700, 470, 380]
    for x, hgt in zip(xs, heights):
        wdt = rng.uniform(64, 110)
        top = H - hgt - 40 * math.sin(t * 1.5 + x)
        md.polygon([(x - wdt / 2, H), (x, top), (x + wdt / 2, H)], fill=255)
        md.polygon([(x, top), (x + wdt / 2, H), (x + wdt * 0.18, H)],
                   fill=150)
    f = apply_mask(np.array(img), mask, CHROME)
    img = Image.fromarray(f)
    d = ImageDraw.Draw(img, "RGBA")
    bob = math.sin(t * math.pi * 2 + 1) * 5
    draw_traveller(d, W * 0.5, H * 0.94, 300, bob=bob, rim=(120, 255, 220))
    f = np.array(img)
    add_glow(f, W * 0.24, 210, 120, (220, 230, 255), 0.5)
    add_glow(f, W * 0.5, H * 0.7, 260, (90, 255, 220), 0.22)
    return f


def shot3(base, t):
    f = base.copy()
    img = Image.fromarray(f)
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy = W * 0.5, H * 0.44
    r = 250 + 14 * math.sin(t * 5)
    draw_sigil(d, cx, cy, r, t * 0.9, (255, 215, 130, 255), width=5)
    draw_sigil(d, cx, cy, r * 0.55, -t * 1.4, (150, 240, 255, 255), width=4)
    # orbiting rune shards
    for i in range(9):
        a = t * 1.1 + i * 2 * math.pi / 9
        ox = cx + math.cos(a) * (r + 60)
        oy = cy + math.sin(a) * (r + 60) * 0.9
        d.polygon([(ox, oy - 16), (ox + 12, oy + 10), (ox - 12, oy + 10)],
                  fill=(255, 200, 120, 230))
    bob = math.sin(t * math.pi * 2 + 2) * 5
    draw_traveller(d, W * 0.5, H * 0.97, 250, bob=bob, rim=(255, 215, 130))
    f = np.array(img)
    add_glow(f, cx, cy, 330, (255, 200, 110), 0.45 + 0.10 * math.sin(t * 5))
    add_glow(f, cx, cy, 130, (160, 240, 255), 0.4)
    return f


def shot4(base, t):
    f = base.copy()
    img = Image.fromarray(f)
    d = ImageDraw.Draw(img, "RGBA")
    # portal ring behind the temple
    cx, cy = W * 0.5, H * 0.42
    d.ellipse([cx - 250, cy - 250, cx + 250, cy + 250],
              outline=(255, 120, 210, 255), width=8)
    d.ellipse([cx - 215, cy - 215, cx + 215, cy + 215],
              outline=(150, 240, 255, 200), width=4)
    # chrome columns
    mask = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask)
    for x in (90, 630):
        md.rectangle([x - 42, 300, x + 42, H], fill=255)
        md.polygon([(x - 62, 300), (x + 62, 300), (x + 42, 260),
                    (x - 42, 260)], fill=200)
    # floating tetrahedron: chrome facets, slow spin
    s = 150 + 10 * math.sin(t * 4)
    top = (cx, cy - s)
    bl = (cx - s * 0.95, cy + s * 0.62)
    br = (cx + s * 0.95, cy + s * 0.62)
    md.polygon([top, bl, br], fill=255)
    md.polygon([top, bl, (cx, cy + s * 0.62)], fill=95)
    f = apply_mask(np.array(img), mask, CHROME)
    img = Image.fromarray(f)
    d = ImageDraw.Draw(img, "RGBA")
    # tetrahedron facet lines
    d.polygon([top, bl, br], outline=(255, 255, 255, 220), width=3)
    d.line([top, (cx, cy + s * 0.62)], fill=(255, 255, 255, 200), width=3)
    bob = math.sin(t * math.pi * 2 + 0.5) * 5
    draw_traveller(d, W * 0.5, H * 0.95, 280, bob=bob, rim=(255, 140, 210))
    f = np.array(img)
    add_glow(f, cx, cy, 320, (255, 120, 210), 0.45)
    add_glow(f, cx, cy, 140, (150, 240, 255), 0.45)
    return f


def shot5(base, t):
    f = base.copy()
    img = Image.fromarray(f)
    d = ImageDraw.Draw(img, "RGBA")
    # light bridge: glowing diagonal walkway with a luminous deck
    x0, y0, x1, y1 = 40, H * 0.92, W - 40, H * 0.42
    dx, dy = x1 - x0, y1 - y0
    ln = math.hypot(dx, dy)
    nx, ny = -dy / ln, dx / ln  # unit normal
    deck = [(x0 + nx * 34, y0 + ny * 34), (x1 + nx * 34, y1 + ny * 34),
            (x1 - nx * 34, y1 - ny * 34), (x0 - nx * 34, y0 - ny * 34)]
    d.polygon(deck, fill=(90, 160, 220, 70))
    for wdt, col in ((26, (255, 255, 255, 90)), (12, (180, 240, 255, 220)),
                     (4, (255, 255, 255, 255))):
        d.line([x0, y0, x1, y1], fill=col, width=wdt)
    # bridge posts
    for k in range(1, 6):
        px = x0 + (x1 - x0) * k / 6
        py = y0 + (y1 - y0) * k / 6
        d.line([px, py, px, py + 60], fill=(150, 220, 255, 160), width=5)
    # traveller walking along the bridge
    wx = x0 + (x1 - x0) * (0.25 + 0.5 * t)
    wy = y0 + (y1 - y0) * (0.25 + 0.5 * t)
    bob = abs(math.sin(t * math.pi * 6)) * -8
    draw_traveller(d, wx, wy + 8, 320, bob=bob, lean=14, rim=(150, 240, 255))
    # shooting star
    sx = W * (0.15 + 0.7 * t)
    sy = H * (0.16 + 0.10 * t)
    d.line([sx, sy, sx - 260, sy - 72], fill=(255, 255, 255, 230), width=5)
    d.line([sx, sy, sx - 160, sy - 44], fill=(180, 230, 255, 180), width=12)
    f = np.array(img)
    add_glow(f, sx, sy, 150, (200, 235, 255), 0.7)
    add_glow(f, wx, wy - 120, 140, (150, 240, 255), 0.5)
    add_glow(f, W * 0.5, H * 0.95, 300, (255, 130, 210), 0.25)
    return f


def shot6(base, t):
    f = base.copy()
    img = Image.fromarray(f)
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy = W * 0.5, H * 0.52
    # chrome lotus blooming: petals scale with t
    mask = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask)
    bloom = 0.55 + 0.45 * t
    for k in range(7):
        a = -math.pi / 2 + (k - 3) * 0.42
        L = 300 * bloom
        tip = (cx + math.cos(a) * L, cy + math.sin(a) * L * 0.9)
        perp = a + math.pi / 2
        wdt = 95 * bloom
        p1 = (cx + math.cos(perp) * wdt * 0.45, cy + math.sin(perp) * wdt * 0.45)
        p2 = (cx - math.cos(perp) * wdt * 0.45, cy - math.sin(perp) * wdt * 0.45)
        md.polygon([p1, tip, p2], fill=200 + (k % 2) * 55)
    f = apply_mask(np.array(img), mask, CHROME)
    img = Image.fromarray(f)
    d = ImageDraw.Draw(img, "RGBA")
    # orrery rings with small planets
    for rr, col in ((330, (150, 240, 255, 200)), (400, (255, 170, 220, 170))):
        d.ellipse([cx - rr, cy - rr * 0.42, cx + rr, cy + rr * 0.42],
                  outline=col, width=3)
    for k, (rr, sp, col, pr) in enumerate(
            ((330, 0.9, (150, 240, 255), 16), (400, -0.6, (255, 170, 220), 12),
             (330, 0.9, (255, 230, 140), 10))):
        a = t * sp + k * 2.1
        ox = cx + math.cos(a) * rr
        oy = cy + math.sin(a) * rr * 0.42
        d.ellipse([ox - pr, oy - pr, ox + pr, oy + pr], fill=col + (255,))
    bob = math.sin(t * math.pi * 2 + 3) * 5
    draw_traveller(d, W * 0.5, H * 0.96, 240, bob=bob, rim=(255, 180, 220))
    f = np.array(img)
    add_glow(f, cx, cy, 300, (255, 180, 215), 0.5 + 0.15 * math.sin(t * 4))
    return f


def shot7(base, t):
    f = base.copy()
    img = Image.fromarray(f)
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy = W * 0.5, H * 0.46
    # expanding mandala rings
    for k in range(3):
        rr = 90 + ((t * 1.6 + k * 0.33) % 1.0) * 300
        alpha = int(230 * (1 - ((t * 1.6 + k * 0.33) % 1.0)))
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                  outline=(255, 220, 140, max(alpha, 0)), width=5)
    # rays
    for i in range(16):
        a = t * 0.5 + i * math.pi / 8
        x1 = cx + math.cos(a) * 130
        y1 = cy + math.sin(a) * 130
        x2 = cx + math.cos(a) * 330
        y2 = cy + math.sin(a) * 330
        d.line([x1, y1, x2, y2], fill=(255, 210, 120, 90), width=4)
    draw_sigil(d, cx, cy, 120, t * 1.2, (255, 220, 140, 255), width=4)
    # traveller raising the staff
    bob = math.sin(t * math.pi * 2) * 4
    draw_traveller(d, W * 0.5, H * 0.9, 380, bob=bob, lean=-8,
                   rim=(255, 220, 140))
    f = np.array(img)
    add_glow(f, cx, cy, 380, (255, 205, 120), 0.65)
    add_glow(f, W * 0.5, H * 0.9 - 420, 130, (255, 240, 180), 0.55)
    return f


def shot8(base, t):
    f = base.copy()
    img = Image.fromarray(f)
    d = ImageDraw.Draw(img, "RGBA")
    # two suns rising on the horizon, high and clear of the traveller
    hy = int(H * 0.50)
    for sx, sr, col in ((W * 0.30, 110, (255, 225, 160, 255)),
                        (W * 0.70, 82, (255, 190, 150, 255))):
        d.ellipse([sx - sr, hy - sr, sx + sr, hy + sr], fill=col)
    # cliff silhouette, low so the suns stay visible
    d.polygon([(0, H), (0, H * 0.84), (W * 0.42, H * 0.78),
               (W * 0.62, H * 0.82), (W, H * 0.79), (W, H)],
              fill=(14, 8, 34, 255))
    # faint sigil in the dawn sky, same motif as shot 1
    draw_sigil(d, W * 0.5, H * 0.24, 120 + 6 * math.sin(t * 5), t * 0.2,
               (255, 200, 160, 200), width=3)
    bob = math.sin(t * math.pi * 2) * 5
    draw_traveller(d, W * 0.5, H * 0.88, 380, bob=bob, rim=(255, 210, 150))
    f = np.array(img)
    add_glow(f, W * 0.30, hy, 240, (255, 215, 150), 0.55)
    add_glow(f, W * 0.70, hy, 190, (255, 180, 140), 0.45)
    add_glow(f, W * 0.5, H * 0.24, 170, (255, 200, 160), 0.3)
    return f


SHOTS = [shot1, shot2, shot3, shot4, shot5, shot6, shot7, shot8]

DEEP_VIOLET = [(0.0, (8, 4, 26)), (0.35, (38, 12, 78)), (0.6, (96, 28, 110)),
               (0.8, (190, 60, 130)), (1.0, (255, 150, 180))]
TEAL_VIOLET = [(0.0, (4, 10, 30)), (0.4, (20, 40, 90)), (0.65, (70, 40, 120)),
               (0.85, (200, 90, 150)), (1.0, (255, 180, 200))]
GOLD_DUSK = [(0.0, (10, 6, 30)), (0.4, (60, 24, 80)), (0.7, (150, 70, 110)),
             (0.9, (240, 140, 120)), (1.0, (255, 210, 160))]
DAWN = [(0.0, (16, 10, 44)), (0.45, (80, 36, 100)), (0.7, (190, 90, 120)),
        (0.9, (255, 170, 130)), (1.0, (255, 225, 170))]

BASES = [
    nebula(11, DEEP_VIOLET),
    nebula(22, TEAL_VIOLET),
    nebula(33, GOLD_DUSK, n_blobs=20),
    nebula(44, DEEP_VIOLET, n_blobs=22),
    nebula(55, TEAL_VIOLET),
    nebula(66, DEEP_VIOLET, n_blobs=24),
    nebula(77, GOLD_DUSK, n_blobs=30),
    nebula(88, DAWN, n_blobs=20),
]


# ---------------------------------------------------------------- audio
def midi_to_freq(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def synth_audio(path):
    sr = 48000
    n = int(DURATION * sr)
    t = np.arange(n, dtype=np.float32) / sr
    # one chord per shot: Am9 Fmaj7 Cmaj7 G6 Em9 Dm9 Fmaj7 Am9
    chords = [[57, 60, 64, 67, 71], [53, 57, 60, 64, 69], [48, 55, 60, 64, 67],
              [55, 59, 62, 64, 67], [52, 55, 59, 62, 66], [50, 53, 57, 60, 65],
              [53, 57, 60, 64, 69], [57, 60, 64, 67, 71]]
    out = np.zeros(n, dtype=np.float32)
    seg = n // N_SHOTS
    for s_idx, chord in enumerate(chords):
        a, b = s_idx * seg, min(n, (s_idx + 1) * seg)
        tt = t[a:b]
        env = np.minimum(1.0, (tt - tt[0]) / 1.2) * np.minimum(
            1.0, (tt[-1] - tt) / 1.2 + 0.001)
        env = np.clip(env, 0, 1) ** 0.7
        for m in chord:
            f0 = midi_to_freq(m)
            for det in (-0.4, 0.0, 0.4):
                out[a:b] += 0.055 * np.sin(2 * np.pi * f0 *
                                           (2 ** (det / 1200.0)) * tt + s_idx)
        # sub bass on the root, one octave down
        out[a:b] += 0.10 * env * np.sin(2 * np.pi * midi_to_freq(chord[0] - 12) * tt)
        out[a:b] *= 1.0  # pad already shaped by env below
        out[a:b] = out[a:b] * (0.35 + 0.65 * env)
    # pentatonic plucks, seeded schedule
    rng = np.random.default_rng(99)
    penta = [69, 72, 74, 76, 79, 81, 84]
    for _ in range(64):
        start = rng.uniform(0.5, DURATION - 2.0)
        m = penta[rng.integers(0, len(penta))]
        f0 = midi_to_freq(m)
        i0 = int(start * sr)
        ln = int(1.6 * sr)
        i1 = min(n, i0 + ln)
        tt = np.arange(i1 - i0, dtype=np.float32) / sr
        decay = np.exp(-tt * 2.6)
        out[i0:i1] += 0.10 * decay * np.sin(2 * np.pi * f0 * tt)
        out[i0:i1] += 0.05 * decay * np.sin(2 * np.pi * f0 * 2 * tt)
    # shimmer: high soft cluster with slow tremolo
    shimmer = np.zeros(n, dtype=np.float32)
    for m in (84, 88, 91):
        shimmer += np.sin(2 * np.pi * midi_to_freq(m) * t)
    out += 0.018 * shimmer * (0.5 + 0.5 * np.sin(2 * np.pi * 0.11 * t))
    # gentle whoosh at each shot change
    for s_idx in range(1, N_SHOTS):
        c = int(s_idx * SHOT_LEN * sr)
        ln = int(0.5 * sr)
        a, b = max(0, c - ln // 2), min(n, c + ln // 2)
        noise = rng.standard_normal(b - a).astype(np.float32)
        env = np.sin(np.pi * np.arange(b - a, dtype=np.float32) / (b - a)) ** 2
        out[a:b] += 0.05 * noise * env
    # master: fade in/out, normalise
    fade = np.minimum(1.0, t / 1.0) * np.minimum(1.0, (DURATION - t) / 1.5)
    out *= np.clip(fade, 0, 1)
    peak = np.max(np.abs(out))
    out = (out / peak * 0.82) if peak > 0 else out
    stereo = np.stack([out, out], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    print("audio written:", path, "peak", round(float(peak), 3))


# ---------------------------------------------------------------- render
def main():
    audio_path = os.path.join(HERE, "audio.wav")
    video_path = os.path.join(HERE, "video.mp4")
    synth_audio(audio_path)

    cmd = ["ffmpeg", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", audio_path,
           "-vf", "scale=1080:1920:flags=lanczos,unsharp=5:5:0.6:5:5:0.0",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-preset", "medium",
           "-c:a", "aac", "-b:a", "128k",
           "-movflags", "+faststart", "-shortest", video_path]
    err_log = open(os.path.join(HERE, "ffmpeg.log"), "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=err_log)
    prev_last = None
    try:
        for fi in range(N_FRAMES):
            sec = fi / FPS
            shot_idx = min(N_SHOTS - 1, int(sec / SHOT_LEN))
            t01 = (sec - shot_idx * SHOT_LEN) / SHOT_LEN
            frame = SHOTS[shot_idx](BASES[shot_idx], t01)
            # 0.4 s crossfade into shots 2..8
            local = fi - int(shot_idx * SHOT_LEN * FPS)
            if shot_idx > 0 and local < 12 and prev_last is not None:
                a = local / 12.0
                frame = clamp_arr(frame.astype(np.float32) * a +
                                  prev_last.astype(np.float32) * (1 - a))
            # fade in from black at the very start, fade out at the very end
            if fi < 15:
                frame = clamp_arr(frame.astype(np.float32) * (fi / 15.0))
            if fi >= N_FRAMES - 30:
                frame = clamp_arr(frame.astype(np.float32) *
                                  ((N_FRAMES - fi) / 30.0))
            proc.stdin.write(frame.tobytes())
            if local == int(SHOT_LEN * FPS) - 1:
                prev_last = frame
            if fi % 150 == 0:
                print(f"frame {fi}/{N_FRAMES} shot {shot_idx + 1}", flush=True)
    except BaseException:
        proc.kill()
        raise
    finally:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
    rc = proc.wait()
    err_log.close()
    if rc != 0:
        print(open(os.path.join(HERE, "ffmpeg.log")).read()[-2000:],
              file=sys.stderr)
        raise SystemExit(f"ffmpeg failed rc={rc}")
    print("video written:", video_path)


if __name__ == "__main__":
    main()
