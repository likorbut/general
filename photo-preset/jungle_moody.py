"""Пресет "Jungle Moody" за референсом: темна low-key обробка,
оливкова/жовта зелень, теплі тіні, матові (підняті) чорні, приглушені кремові світла.

Використання:
    python3 jungle_moody.py вхід.jpg [вхід2.jpg ...] -o out/ [--strength 1.0] [--exposure -0.6]
"""
import argparse, os, sys
import numpy as np
from PIL import Image


def curve(x, pts):
    xs, ys = zip(*pts)
    return np.interp(x, xs, ys)


def rgb_to_hsv(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    m = d > 1e-6
    rm = m & (mx == r); gm = m & (mx == g) & ~rm; bm = m & ~rm & ~gm
    h[rm] = ((g - b)[rm] / d[rm]) % 6
    h[gm] = (b - r)[gm] / d[gm] + 2
    h[bm] = (r - g)[bm] / d[bm] + 4
    h = h * 60.0
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    return h, s, mx


def hsv_to_rgb(h, s, v):
    h = (h % 360) / 60.0
    i = np.floor(h).astype(int) % 6
    f = h - np.floor(h)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    out = np.zeros(h.shape + (3,))
    for k, (a, b, c) in enumerate([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]):
        m = i == k
        out[m] = np.stack([a[m], b[m], c[m]], -1)
    return out


def hue_weight(h, center, width):
    d = np.abs(((h - center + 180) % 360) - 180)
    return np.clip(1 - d / width, 0, 1)


def _box(a, r, axis):
    c = np.cumsum(np.pad(a, [(r + 1, r) if i == axis else (0, 0) for i in range(2)], mode="edge"), axis=axis)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return (hi - lo) / (2 * r + 1)


def _blur(a, r):
    """Наближення гаусового розмиття трьома box-фільтрами."""
    k = max(1, int(r / 1.7))
    for _ in range(3):
        a = _box(_box(a, k, 0), k, 1)
    return a


def local_tonemap(x, compress=0.6, radius_frac=0.04, detail=1.15):
    """Стискає різницю між світлою шкірою і темним фоном (як Highlights-/Shadows+),
    зберігаючи локальний контраст (текстуру)."""
    L = np.clip(0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2], 1e-4, 1)
    logL = np.log2(L)
    r = max(2, int(radius_frac * max(x.shape[:2])))
    base = _blur(logL, r)
    det = logL - base
    anchor = np.log2(0.18)
    newlog = anchor + (base - anchor) * compress + det * detail
    gain = 2 ** (newlog - logL)
    return np.clip(x * gain[..., None], 0, 1)


def grade(rgb, exposure=-0.45):
    x = rgb.astype(np.float64) / 255.0
    # 1. Локальне вирівнювання (приглушити засвічену шкіру, витягнути фон) + експозиція вниз
    x = local_tonemap(x)
    x = np.clip(x * 2 ** exposure, 0, 1)

    # 2. HSL: зелень -> оливкова/жовта, менше насиченості; сині/блакитні гасимо
    h, s, v = rgb_to_hsv(x)
    wg = hue_weight(h, 115, 60)        # зелені
    wy = hue_weight(h, 65, 35)         # жовто-зелені
    wb = hue_weight(h, 210, 50)        # сині/блакитні
    wo = hue_weight(h, 30, 25)         # помаранчеві (шкіра)
    h = h - 22 * wg - 8 * wy          # зсув відтінку в бік оливкового
    s = s * (1 - 0.22 * wg - 0.05 * wy - 0.5 * wb)
    v = v * (1 - 0.12 * wg - 0.1 * wb)  # темніша зелень/небо
    s = s * (1 + 0.05 * wo)
    x = hsv_to_rgb(h, np.clip(s, 0, 1), v)

    # 3. Тональна крива: м'який S-контраст, підняті чорні, притиснуті світла (мат)
    x = curve(x, [(0, 0.045), (0.08, 0.065), (0.25, 0.19), (0.5, 0.44), (0.75, 0.66), (1, 0.77)])

    # 4. Split toning: теплі/оливкові тіні, кремові світла
    lum = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[..., None]
    sh = np.clip(1 - lum / 0.4, 0, 1)
    hi = np.clip((lum - 0.35) / 0.4, 0, 1)
    x = x + sh * np.array([0.012, 0.012, -0.035]) + hi * np.array([0.025, 0.012, -0.03])

    # 5. Загальна насиченість трохи вниз
    lum = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[..., None]
    x = lum + (x - lum) * 0.9
    return np.clip(x * 255, 0, 255)


def add_grain(x, amount=4.0, seed=0):
    rng = np.random.default_rng(seed)
    n = rng.normal(0, amount, x.shape[:2])[..., None]
    return np.clip(x + n, 0, 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--out", default="out")
    ap.add_argument("--strength", type=float, default=1.0, help="0..1 змішування з оригіналом")
    ap.add_argument("--exposure", type=float, default=-0.45, help="у стопах")
    ap.add_argument("--grain", type=float, default=4.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for p in a.inputs:
        im = Image.open(p)
        exif = im.info.get("exif")
        src = np.asarray(im.convert("RGB")).astype(np.float64)
        g = grade(src, a.exposure)
        g = src + (g - src) * a.strength
        if a.grain:
            g = add_grain(g, a.grain)
        name = os.path.splitext(os.path.basename(p))[0] + "_moody.jpg"
        kw = {"quality": 95}
        if exif:
            kw["exif"] = exif
        Image.fromarray(g.astype(np.uint8)).save(os.path.join(a.out, name), **kw)
        print("✓", name)


if __name__ == "__main__":
    main()
