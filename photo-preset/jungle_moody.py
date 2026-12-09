"""Пресет "Jungle Moody" (v4, портретна логіка ретушера).

Принцип: люди лишаються правильно експонованими й живими, а похмурість
створюється фоном — зелень темніша, оливкова, приглушена; м'який мат у тінях,
кремові світла, легка віньєтка.

Кроки:
 1. Highlight roll-off — м'яке "плече" лише для найсвітліших ділянок (пересвіт шкіри),
    середні тони (обличчя) не чіпаємо.
 2. HSL: зелені/жовто-зелені -> оливкові, темніші й менш насичені; блакитні гасимо;
    помаранчеві (шкіра) трохи світліші й менш "червоні".
 3. Маска "не-шкіра": фон додатково затемнюється, шкіра ні.
 4. Тональна крива з легким матом і приглушеною стелею.
 5. Split toning: теплі оливкові тіні, кремові світла (захист шкіри).
 6. Clarity дрібного радіуса для текстури (без "сірих" ореолів).
 7. М'яка віньєтка.

Використання:
    python3 jungle_moody.py вхід.jpg [...] -o out/ [--mood 1.0] [--face 0.0] [--grain 0]
      --mood  сила затемнення фону (0..1.5)
      --face  корекція яскравості людей у стопах (наприклад 0.15 або -0.15)
"""
import argparse, os
import numpy as np
from PIL import Image


# ---------- утиліти ----------
def _box(a, r, axis):
    pad = [(r + 1, r) if i == axis else (0, 0) for i in range(a.ndim)]
    c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return (hi - lo) / (2 * r + 1)


def blur(a, r):
    k = max(1, int(r / 1.7))
    for _ in range(3):
        a = _box(_box(a, k, 0), k, 1)
    return a


def luma(x):
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


def smoothstep(e0, e1, v):
    t = np.clip((v - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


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
    return h * 60.0, np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0), mx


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


def hue_w(h, center, width):
    d = np.abs(((h - center + 180) % 360) - 180)
    return np.clip(1 - d / width, 0, 1)


def curve(x, pts):
    xs, ys = zip(*pts)
    return np.interp(x, xs, ys)


# ---------- обробка ----------
def skin_mask(x):
    """Ймовірність шкіри/волосся-теплих тонів (відтінок 5-45°, помірна насиченість, не темне)."""
    h, s, v = rgb_to_hsv(x)
    m = hue_w(h, 25, 35) * smoothstep(0.04, 0.12, s) * smoothstep(0.2, 0.35, v)
    return np.clip(blur(m, max(2, int(0.01 * max(x.shape[:2])))) * 2.0, 0, 1)


def grade(rgb, mood=1.0, face=0.0):
    x = rgb.astype(np.float64) / 255.0
    H, W = x.shape[:2]
    skin = skin_mask(x)

    # 1. Highlight roll-off: тільки >0.72 м'яко стискаємо (прибирає пересвіт шкіри)
    L = luma(x)
    knee = 0.72
    Lr = np.where(L > knee, knee + (1 - knee) * np.tanh((L - knee) / (1 - knee) * 1.3) / 1.3 * 0.9, L)
    x = x * (Lr / np.maximum(L, 1e-4))[..., None]
    x = np.clip(x * 2 ** face, 0, 1)

    # 2. HSL
    h, s, v = rgb_to_hsv(np.clip(x, 0, 1))
    wg = hue_w(h, 120, 55)   # зелені
    wy = hue_w(h, 70, 30)    # жовто-зелені
    wc = hue_w(h, 195, 45)   # блакитні/сині
    wo = hue_w(h, 25, 20)    # шкіра
    h = h - 18 * wg - 8 * wy
    s = s * (1 - 0.28 * wg - 0.12 * wy - 0.55 * wc + 0.06 * wo)
    v = v * (1 - (0.22 * wg + 0.10 * wy + 0.25 * wc) * mood) 
    x = hsv_to_rgb(h, np.clip(s, 0, 1), np.clip(v, 0, 1))

    # 3. Фон темніший: тільки там, де зелень/холодні тони (шкіру фізично не зачіпає)
    hv, sv, _ = rgb_to_hsv(np.clip(x, 0, 1))
    foliage = np.clip(hue_w(hv, 110, 70) + hue_w(hv, 190, 50), 0, 1) * smoothstep(0.05, 0.2, sv)
    foliage = blur(foliage, max(1, int(0.003 * max(H, W))))
    x = x * (1 - 0.15 * mood * foliage[..., None])

    # 4. Тональна крива: мат у тінях, середина без змін, приглушена стеля
    x = curve(x, [(0, 0.035), (0.06, 0.055), (0.2, 0.175), (0.45, 0.44), (0.7, 0.69), (0.9, 0.84), (1, 0.89)])

    # 5. Split toning
    L = luma(x)[..., None]
    sh = np.clip(1 - L / 0.35, 0, 1)
    hi = np.clip((L - 0.45) / 0.4, 0, 1)
    x = x + sh * np.array([0.008, 0.010, -0.018]) + hi * np.array([0.012, 0.004, -0.014])

    # 6. Clarity дрібного радіуса (текстура листя, волосся), шкіру не чіпаємо
    L = luma(x)
    r = max(2, int(0.01 * max(H, W)))
    det = L - blur(L, r)
    x = x + (det * 0.3 * foliage * (1 - skin))[..., None]

    # 7. Віньєтка
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / np.sqrt(2)
    x = x * (1 - 0.22 * mood * smoothstep(0.45, 1.0, d))[..., None]

    # загальна насиченість трохи вниз
    L = luma(x)[..., None]
    k = (0.9 + 0.1 * skin)[..., None]   # шкіру не знебарвлюємо
    x = L + (x - L) * k
    return np.clip(x * 255, 0, 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--out", default="out")
    ap.add_argument("--mood", type=float, default=1.0)
    ap.add_argument("--face", type=float, default=0.0)
    ap.add_argument("--grain", type=float, default=0.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for p in a.inputs:
        im = Image.open(p)
        exif = im.info.get("exif")
        src = np.asarray(im.convert("RGB")).astype(np.float64)
        g = grade(src, a.mood, a.face)
        if a.grain:
            g = np.clip(g + np.random.default_rng(0).normal(0, a.grain, g.shape[:2])[..., None], 0, 255)
        name = os.path.splitext(os.path.basename(p))[0] + "_moody.jpg"
        kw = {"quality": 95, "subsampling": 0}
        if exif:
            kw["exif"] = exif
        Image.fromarray(np.round(g).astype(np.uint8)).save(os.path.join(a.out, name), **kw)
        print("✓", name)


if __name__ == "__main__":
    main()
