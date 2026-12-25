"""Uygulamaya özgü vektör çizimleri. Harici görsel veya ağ isteği yok."""

from base64 import b64encode
from itertools import pairwise
from math import cos, exp, sin
from random import Random


def uri(svg):
    return 'url("data:image/svg+xml;base64,' + b64encode(svg.encode()).decode() + '")'


def pine(rng, i):
    # Dallar gövdenin iki yanında farklı uzunluk ve yükseltiye sahip.
    arms, light = [], []
    for side in (-1, 1):
        for k in range(1, 19):
            y = k * 4.5 + rng.uniform(-2, 2)
            w = side * (1.4 + y * 0.19) * rng.uniform(0.72, 1.24)
            dy = 4 + abs(w) * 0.52
            pts = [
                (0, y - 5),
                (w * 0.43, y + dy * 0.26),
                (w * 0.38, y + dy * 0.05),
                (w * 0.71, y + dy * 0.56),
                (w * 0.73, y + dy * 0.36),
                (w, y + dy),
                (w * 0.57, y + dy * 0.82),
                (w * 0.7, y + dy + 1),
                (w * 0.31, y + dy * 0.75),
                (w * 0.45, y + dy + 1),
                (0, y + dy * 0.66),
            ]
            arms.append("M" + " ".join(f"{x:.1f},{z:.1f}" for x, z in pts) + "Z")
            if side == -1:
                light.append(f"M0 {y - 5:.1f}l{w:.1f} {dy + 5:.1f} {-0.68 * w:.1f} -{dy * 0.48:.1f}Z")
    return (
        f'<g id="p{i}"><path d="M-1.2 100L0 0 1.2 100Z{"".join(arms)}"/>'
        f'<path fill="#91f4da" opacity=".13" d="{"".join(light)}"/></g>'
    )


def panorama():
    r = Random(517)
    parts = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 220" preserveAspectRatio="none">
    <defs>
    <linearGradient id="sky" x2="0" y2="1"><stop stop-color="#30617b"/><stop offset=".5" stop-color="#f8b888"/><stop offset=".8" stop-color="#ffd798"/></linearGradient>
    <radialGradient id="haze" cx=".68" cy=".4" r=".46" gradientTransform="translate(0 -.66) scale(1 2.65)">
    <stop stop-color="#fff8bf"/><stop offset=".2" stop-color="#ffbc75" stop-opacity=".95"/><stop offset=".5" stop-color="#f48759" stop-opacity=".52"/><stop offset="1" stop-color="#ff9568" stop-opacity="0"/></radialGradient>
    <linearGradient id="river" x2=".4" y2="1"><stop stop-color="#fff6b2"/><stop offset=".32" stop-color="#ffbc6c"/><stop offset=".65" stop-color="#79d1c1"/><stop offset="1" stop-color="#267190"/></linearGradient>
    <linearGradient id="mist" x2="0" y2="1"><stop stop-color="#ffd698" stop-opacity="0"/><stop offset="1" stop-color="#ffd491" stop-opacity=".56"/></linearGradient>
    <linearGradient id="veil"><stop stop-color="#10263a"/><stop offset=".33" stop-color="#10263a" stop-opacity=".98"/><stop offset=".55" stop-color="#10263a" stop-opacity=".28"/><stop offset=".72" stop-color="#10263a" stop-opacity="0"/></linearGradient>"""
    ]
    parts.extend(pine(r, i) for i in range(4))
    parts.append("""</defs><path fill="url(#sky)" d="M0 0H1100V220H0Z"/><path fill="url(#haze)" d="M0 0H1100V220H0Z"/>
    <circle cx="753" cy="79" r="35" fill="#fff7c6"/><circle cx="753" cy="79" r="42" stroke="#fff4b9" opacity=".35" fill="none"/>""")
    for _ in range(40):
        x, y = r.randrange(320, 1100), r.randrange(18, 92)
        parts.append(
            f'<path d="M{x} {y}l{r.randrange(10, 160)} -2 -36 3Z" fill="#fff4d1" opacity=".19"/>'
        )

    # Sırtlar, kayalık yüzeyler ve vadi sisi.
    def ridge(coords, fill, shade, bottom):
        peaks = list(zip(coords[::2], coords[1::2]))
        outline = []
        for (x, y), (u, v) in pairwise(peaks):
            for j in range(x, u, 3):
                outline.append(f"{j},{y + (j - x) * (v - y) / (u - x) + r.uniform(-2.1, 2.1):.1f}")
        parts.append(f'<path fill="{fill}" d="M{" ".join(outline)}V225H0Z"/>')
        for k in range(1, len(peaks) - 1):
            x, y = peaks[k]
            if y >= peaks[k - 1][1] or y >= peaks[k + 1][1]:
                continue
            sign = 1 if x < 750 else -1
            for _ in range(14):
                dx = r.randint(6, 104) * sign
                dy = abs(dx) * 0.45 + r.randint(11, 34)
                parts.append(
                    f'<path fill="{shade}" opacity=".24" d="M{x} {y}l{dx * 0.3:.1f} {dy * 0.48:.1f} -8 2 {dx * 0.77:.1f} {dy * 0.68:.1f}Z"/>'
                )
        if bottom:
            parts.append(f'<path fill="url(#mist)" d="M0 {bottom - 55}h1100v55H0Z"/>')

    ridge(
        [
            0,
            65,
            450,
            85,
            570,
            50,
            641,
            89,
            679,
            73,
            693,
            78,
            717,
            70,
            760,
            105,
            815,
            63,
            844,
            76,
            923,
            28,
            1099,
            87,
            1102,
            70,
        ],
        "#9a7974",
        "#ffd69e",
        122,
    )
    ridge(
        [
            0,
            128,
            434,
            93,
            505,
            51,
            540,
            67,
            582,
            29,
            608,
            54,
            625,
            49,
            681,
            100,
            718,
            112,
            758,
            133,
            849,
            82,
            887,
            49,
            915,
            73,
            994,
            45,
            1102,
            119,
        ],
        "#44617a",
        "#ffbd81",
        145,
    )
    ridge(
        [
            0,
            139,
            390,
            67,
            446,
            35,
            515,
            87,
            547,
            77,
            626,
            125,
            685,
            136,
            732,
            153,
            798,
            130,
            866,
            105,
            905,
            93,
            1005,
            50,
            1102,
            98,
        ],
        "#1d5265",
        "#54bab0",
        160,
    )

    def grove(start, end, level, colour, h, step):
        points = [(x, level(x)) for x in range(start, end + step, step)]
        line = " ".join(f"{x},{y:.1f}" for x, y in points)
        parts.append(
            f'<g fill="{colour}"><path d="M{line}L{end - 110 if end < 710 else end} 249H{start - 32}Z"/>'
        )
        for x, y in points:
            size = h * r.uniform(0.28, 1.1)
            parts.append(
                f'<use href="#p{r.randrange(4)}" transform="translate({x} {y - size + 3:.1f}) scale({size / 100:.3f})"/>'
            )
        parts.append("</g>")

    grove(250, 1100, lambda x: 166 - abs(x - 727) * 0.18 + 6 * sin(x / 34), "#26706f", 20, 3)
    parts.append(
        '<path fill="url(#river)" d="M710 157q85 4 20 10t67 12q100 9-55 26l-53 22H506q43-22 184-30t26-20q-47-7 13-13l-2-2Z"/>'
    )
    grove(160, 673, lambda x: 177 - (676 - x) * 0.23 + 6 * sin(x / 36), "#135361", 37, 4)
    grove(420, 697, lambda x: 203 - (685 - x) * 0.18 + 5 * cos(x / 34), "#124354", 26, 4)
    grove(817, 1100, lambda x: 181 - (x - 817) * 0.37 + 6 * sin(x / 29), "#124652", 54, 5)
    grove(255, 580, lambda x: 219 - (577 - x) * 0.34 + 6 * sin(x / 31), "#0b3848", 80, 7)
    grove(748, 1100, lambda x: 230 - (x - 748) * 0.32 + 5 * cos(x / 30), "#082e3d", 76, 7)
    grove(330, 476, lambda x: 236 - (476 - x) * 0.26, "#0b2435", 148, 14)
    grove(873, 1108, lambda x: 244 - (x - 873) * 0.18, "#071f30", 140, 15)
    for x, y, h in [
        (931, 242, 195),
        (1023, 259, 256),
        (1072, 237, 199),
        (852, 245, 126),
        (524, 241, 112),
        (488, 247, 165),
        (396, 230, 215),
    ]:
        parts.append(
            f'<use href="#p2" transform="translate({x} {y - h}) scale({h / 100})" fill="#071c2b"/>'
        )
    for x, y, w in [(645, 35, 11), (669, 24, 8), (694, 41, 6), (804, 56, 6)]:
        parts.append(
            f'<path transform="translate({x} {y}) scale({w / 10})" d="M-11 -3Q-4 -3 0 1Q5 -4 11 -4Q3 -1 0 4Q-5 -1 -11 -3" fill="#243747"/>'
        )
    parts.append('<path fill="url(#veil)" d="M0 0H1100V220H0Z"/></svg>')
    return "".join(parts)


def contours():
    curves = []
    for i in range(39):
        points = []
        for j in range(111):
            x = j * 3 - 15
            t = x + i * 1.9
            y = (
                97
                + i * 2.2
                + sin(t / 18) * 5
                + cos(t / 45) * 9
                - 76 * exp(-(((t - 206) / 40) ** 2))
                - 37 * exp(-(((t - 106) / 25) ** 2))
            )
            points.append(f"{x},{y:.1f}")
        curves.append(f'<path d="M{" ".join(points)}"/>')
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 155" preserveAspectRatio="none">'
        '<g fill="none" stroke="#47e5cd" stroke-width=".85" opacity=".46">'
        + "".join(curves)
        + "</g></svg>"
    )


def icon(name):
    paths = {
        "layers": "M12 2 1 8l11 6 11-6Z M2 12l10 5.5L22 12 M2 16l10 5.5L22 16",
        "mount": "M1 20 10 4l9 16ZM14 11l3-5 6 14h-4M6 11l4 2 3-3",
        "forest": "M8 2 3 9h2l-4 6h14l-4-6h2ZM8 15v6M16 5l4 6h-2l5 6h-9M17 17v4",
        "nodes": "M9 2h6v5H9zM12 7v5M5 17v-5h14v5M2 17h6v5H2ZM16 17h6v5h-6Z",
        "knn": "M5 5h.1M18 4h.1M11 12h.1M5 20h.1M20 18h.1M7 7l2 3m4 0 3-4m-3 8 5 3M7 18l2-3M8 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0M3 5a2 2 0 1 0 4 0 2 2 0 1 0-4 0M16 4a2 2 0 1 0 4 0 2 2 0 1 0-4 0M3 20a2 2 0 1 0 4 0 2 2 0 1 0-4 0M18 18a2 2 0 1 0 4 0 2 2 0 1 0-4 0",
        "target": "M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0M8 12a4 4 0 1 0 8 0 4 4 0 1 0-8 0M12 1v4m0 14v4M1 12h4m14 0h4",
        "data": "M3 6a9 4 0 1 0 18 0 9 4 0 1 0-18 0M3 6v12a9 4 0 0 0 18 0V6M3 12a9 4 0 0 0 18 0",
        "bars": "M4 4v16h17M8 14h6M8 9h12M8 4h8",
    }
    return f'<svg xmlns="http://www.w3.org/2000/svg" aria-hidden="true" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#6cf3d4" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="{paths[name]}"/></svg>'
