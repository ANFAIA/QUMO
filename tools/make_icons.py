#!/usr/bin/env python3
"""Write the QUMO icon set to docs/website/icons/: 24x24 pixels, one pixel lines, ordered dithering.

Lilac is Quantum, orange is AI. The number next to each icon is its AI share
(0 to 1) and decides how much orange it gets. Classic interface actions
(terminal, python, docs, search, copy, link) are solid orange whatever their share.
"""
import pathlib

OUT = pathlib.Path(__file__).resolve().parent.parent / "docs" / "website" / "icons"
BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]
N = 24


def rect(s, x, y, w, h):
    s.update((i, j) for i in range(x, x + w) for j in range(y, y + h))


def line(s, x0, y0, x1, y1):
    n = max(abs(x1 - x0), abs(y1 - y0)) or 1
    s.update((round(x0 + (x1 - x0) * i / n), round(y0 + (y1 - y0) * i / n)) for i in range(n + 1))


def path(s, *points):
    for a, b in zip(points, points[1:]):
        line(s, *a, *b)


def frame(s, x, y, w, h):
    """Rectangle outline with the four corner pixels left out, which reads as rounded."""
    rect(s, x + 1, y, w - 2, 1); rect(s, x + 1, y + h - 1, w - 2, 1)
    rect(s, x, y + 1, 1, h - 2); rect(s, x + w - 1, y + 1, 1, h - 2)


def circle(s, cx, cy, r):
    s.update((x, y) for x in range(N) for y in range(N) if abs(((x - cx) ** 2 + (y - cy) ** 2) ** .5 - r) < .5)


def qubit(s):
    circle(s, 11.5, 11.5, 9.5); line(s, 3, 12, 20, 12); line(s, 11, 11, 15, 7); rect(s, 15, 5, 2, 2)


def circuit(s):
    path(s, (1, 7), (4, 7)); frame(s, 4, 4, 7, 7); line(s, 11, 7, 22, 7); line(s, 1, 17, 22, 17)
    rect(s, 15, 6, 3, 3); line(s, 16, 9, 16, 20); circle(s, 16, 17, 3)


def compiler(s):
    for cx, cy in ((4, 5), (4, 18), (12, 12), (20, 12)):
        circle(s, cx, cy, 2.3)
    line(s, 6, 7, 10, 10); line(s, 6, 16, 10, 14); line(s, 15, 12, 17, 12)


def simulator(s):
    for x, top in ((3, 15), (7, 10), (11, 3), (15, 13), (19, 7)):
        frame(s, x, top, 3, 21 - top)
    line(s, 1, 21, 22, 21)


def gpu(s):
    frame(s, 4, 4, 16, 16); frame(s, 8, 8, 8, 8)
    for p in (7, 11, 16):
        line(s, p, 1, p, 3); line(s, p, 20, p, 22); line(s, 1, p, 3, p); line(s, 20, p, 22, p)


def error_correction(s):
    for x in (3, 11, 19):
        for y in (3, 11, 19):
            frame(s, x - 1, y - 1, 3, 3)
    for x in (3, 11, 19):
        line(s, x, 5, x, 9); line(s, x, 13, x, 17)
        line(s, 5, x, 9, x); line(s, 13, x, 17, x)


def algorithms(s):
    path(s, (2, 2), (2, 21), (21, 21)); path(s, (5, 4), (7, 11), (10, 15), (14, 17), (20, 18))


def hardware(s):
    line(s, 7, 2, 16, 2); line(s, 11, 2, 11, 6); line(s, 4, 7, 19, 7); line(s, 6, 8, 6, 12); line(s, 17, 8, 17, 12)
    line(s, 5, 13, 18, 13); line(s, 11, 14, 11, 16); frame(s, 8, 17, 8, 5)


def agent(s):
    line(s, 11, 2, 11, 5); rect(s, 10, 1, 3, 2); frame(s, 3, 6, 18, 13)
    frame(s, 7, 10, 4, 4); frame(s, 13, 10, 4, 4); line(s, 1, 11, 1, 14); line(s, 22, 11, 22, 14); line(s, 8, 21, 15, 21)


def terminal(s):
    frame(s, 1, 3, 22, 18); path(s, (5, 8), (9, 12), (5, 16)); line(s, 12, 16, 17, 16)


def python_code(s):
    path(s, (7, 6), (2, 11), (2, 12), (7, 17)); path(s, (16, 6), (21, 11), (21, 12), (16, 17)); line(s, 14, 4, 9, 19)


def docs(s):
    path(s, (14, 2), (5, 2), (4, 3), (4, 20), (5, 21), (18, 21), (19, 20), (19, 7), (14, 2))
    path(s, (14, 2), (14, 7), (19, 7)); line(s, 8, 11, 15, 11); line(s, 8, 14, 15, 14); line(s, 8, 17, 12, 17)


def benchmark(s):
    circle(s, 11.5, 12.5, 9.5); line(s, 11, 12, 15, 8); rect(s, 11, 12, 2, 2)
    line(s, 11, 4, 11, 5); line(s, 4, 12, 5, 12); line(s, 18, 12, 19, 12)


def copy(s):
    # small 12x12 grid, one pixel lines: two stacked pages
    frame(s, 4, 4, 8, 8)
    line(s, 1, 0, 6, 0); line(s, 0, 1, 0, 6); line(s, 1, 7, 2, 7); line(s, 7, 1, 7, 2)


def search(s):
    circle(s, 9.5, 9.5, 7.5); line(s, 15, 15, 21, 21); line(s, 16, 15, 21, 20)


def link(s):
    # deliberately coarse (16x16, 2x2 blocks): the arrow on the cards should read as pixel art
    for y, row in enumerate((".XXXXX", "....XX", "...X.X", "..X..X", ".X....", "X.....")):
        for x, cell in enumerate(row):
            if cell == "X":
                rect(s, 2 + x * 2, 2 + y * 2, 2, 2)


# name, drawing, AI share
ICONS = [("qubit", qubit, 0), ("circuit", circuit, 0), ("compiler", compiler, .6), ("simulator", simulator, .1),
         ("gpu", gpu, .5), ("error-correction", error_correction, .15), ("algorithms", algorithms, .35),
         ("hardware", hardware, 0), ("agent", agent, 1), ("terminal", terminal, 1), ("python", python_code, 1),
         ("docs", docs, 1), ("benchmark", benchmark, .15), ("search", search, 1), ("copy", copy, 1), ("link", link, 1)]
STYLE = ("<style>.q{fill:#3d3fd6}.a{fill:#c2410c}.t{fill:#14172b}.bg{fill:#f5f6fb}"
         "@media (prefers-color-scheme:dark){.q{fill:#9da0ff}.a{fill:#ffa36b}.t{fill:#e8eaf8}.bg{fill:#0e1020}}</style>")


# one fixed palette per file: the page picks the file with <picture>
LIGHT = "<style>.q{fill:#3d3fd6}.a{fill:#c2410c}</style>"
DARK = "<style>.q{fill:#9da0ff}.a{fill:#ffa36b}</style>"


def size(draw):
    return {link: 16, copy: 12}.get(draw, N)


def paths(draw, share):
    cells = set()
    draw(cells)
    cls = {"q": [], "a": []}
    cells = sorted(c for c in cells if 0 <= c[0] < size(draw) and 0 <= c[1] < size(draw))
    lo, hi = min(x + y for x, y in cells), max(x + y for x, y in cells)
    for x, y in cells:
        # Two colours always read from classical to quantum: orange at the top left, lilac at the
        # bottom right. The share moves the border between them.
        t = (x + y - lo) / (hi - lo)
        v = share if share in (0, 1) else share + (.5 - t) * 2
        cls["a" if v > (BAYER[y % 4][x % 4] + .5) / 16 else "q"].append(f"M{x} {y}h1v1h-1z")
    return "".join(f'<path class="{k}" d="{"".join(v)}"/>' for k, v in cls.items() if v)


# The name in the shapes of the Tiny5 pixel font (SIL Open Font License), each font pixel split in 2x2 so that
# the colours can be dithered: lilac on "QU", through a dithered border, to orange on "MO".
LETTERS = (".XX.|X..X|X..X|X..X|.XX.|...X", "X..X|X..X|X..X|X..X|.XX.|....",
           "X...X|XX.XX|X.X.X|X...X|X...X|.....", ".XX.|X..X|X..X|X..X|.XX.|....")


def wordmark():
    on, left = [], 0
    for drawing in LETTERS:
        rows = drawing.split("|")
        on += [(left + x * 2 + i, y * 2 + j) for y, row in enumerate(rows) for x, c in enumerate(row) if c == "X"
               for i in range(2) for j in range(2)]
        left += len(rows[0]) * 2 + 2
    width = left - 2
    cells = {"q": [], "a": []}
    for x, y in sorted(on):
        orange = (x / (width - 1) - .5) * 2.4 + .5
        cells["a" if orange > (BAYER[y % 4][x % 4] + .5) / 16 else "q"].append(f"M{x} {y}h1v1h-1z")
    return width, "".join(f'<path class="{k}" d="{"".join(v)}"/>' for k, v in cells.items())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    head = '<svg xmlns="http://www.w3.org/2000/svg" shape-rendering="crispEdges" '
    sheet = []
    for i, (name, draw, share) in enumerate(ICONS):
        for suffix, style in (("", LIGHT), ("-dark", DARK)):
            (OUT / f"{name}{suffix}.svg").write_text(
                f'{head}viewBox="0 0 {size(draw)} {size(draw)}" width="{size(draw)}" height="{size(draw)}" role="img" aria-label="{name}">{style}{paths(draw, share)}</svg>\n')
        x, y = i % 5 * 36, i // 5 * 36
        sheet.append(f'<g transform="translate({x + 6} {y + 3})">{paths(draw, share)}</g>'
                     f'<text class="t" x="{x + 18}" y="{y + 33}" font-family="monospace" font-size="3.4" text-anchor="middle">{name}</text>')
    width, letters = wordmark()
    for suffix, style in (("", LIGHT), ("-dark", DARK)):
        (OUT / f"wordmark{suffix}.svg").write_text(
            f'{head}viewBox="0 0 {width} 12" width="{width}" height="12" role="img" aria-label="QUMO">{style}{letters}</svg>\n')
    (OUT / "sheet.svg").write_text(
        f'{head}viewBox="0 0 180 144">{STYLE}<rect class="bg" width="180" height="144"/>{"".join(sheet)}</svg>\n')
    print(len(ICONS), "icons in", OUT)


if __name__ == "__main__":
    main()
