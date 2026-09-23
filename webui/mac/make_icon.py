"""Draw Loca's app icon, with nothing installed.

macOS wants an ``.icns``, which ``iconutil`` builds from a folder of PNGs — but
nothing on a stock Mac turns an SVG into those PNGs. Pillow would do it in three
lines and is exactly the kind of dependency this project does not take, so the
few hundred bytes of PNG encoding and the one shape are done here instead.
"""

from __future__ import annotations

import struct
import subprocess
import sys
import zlib
from pathlib import Path

BG = (0x0E, 0x14, 0x1E)
ACCENT = (0x4E, 0xE2, 0xC2)
VIOLET = (0xA7, 0x8B, 0xFA)

# The sizes iconutil expects, as (pixels, filename).
ICONSET = [
    (16, "icon_16x16.png"), (32, "icon_16x16@2x.png"),
    (32, "icon_32x32.png"), (64, "icon_32x32@2x.png"),
    (128, "icon_128x128.png"), (256, "icon_128x128@2x.png"),
    (256, "icon_256x256.png"), (512, "icon_256x256@2x.png"),
    (512, "icon_512x512.png"), (1024, "icon_512x512@2x.png"),
]


def _png(size: int, rows: list[bytearray]) -> bytes:
    raw = b"".join(b"\x00" + bytes(row) for row in rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def _segment_distance(px: float, py: float, ax: float, ay: float,
                      bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    length = dx * dx + dy * dy
    t = 0.0 if length == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length))
    cx, cy = ax + t * dx, ay + t * dy
    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5


def _draw(size: int, supersample: int = 3) -> list[bytearray]:
    """The mark: a rounded slab, a cyan chevron, a violet underscore."""
    n = size * supersample
    u = n / 32.0  # the shape is described on a 32-unit grid, like the favicon
    radius = 6 * u
    strokes = [
        # (ax, ay, bx, by, half-width, colour)
        (8 * u, 10 * u, 13 * u, 16 * u, 1.25 * u, ACCENT),
        (13 * u, 16 * u, 8 * u, 22 * u, 1.25 * u, ACCENT),
        (17 * u, 22 * u, 24 * u, 22 * u, 1.25 * u, VIOLET),
    ]

    acc = [[[0.0, 0.0, 0.0, 0.0] for _ in range(size)] for _ in range(size)]
    for y in range(n):
        py = y + 0.5
        for x in range(n):
            px = x + 0.5
            # rounded-rect mask
            qx = max(radius - px, px - (n - radius), 0.0)
            qy = max(radius - py, py - (n - radius), 0.0)
            if (qx * qx + qy * qy) ** 0.5 > radius:
                continue
            colour = BG
            for ax, ay, bx, by, half, ink in strokes:
                if _segment_distance(px, py, ax, ay, bx, by) <= half:
                    colour = ink
                    break
            cell = acc[y // supersample][x // supersample]
            cell[0] += colour[0]
            cell[1] += colour[1]
            cell[2] += colour[2]
            cell[3] += 255

    per = supersample * supersample
    rows = []
    for row in acc:
        out = bytearray()
        for r, g, b, a in row:
            # Colour is averaged over covered samples only, so the rounded edge
            # fades in alpha rather than towards black.
            covered = a / 255.0
            if covered == 0:
                out += bytes((0, 0, 0, 0))
                continue
            out += bytes((
                int(r / covered), int(g / covered), int(b / covered), int(a / per)
            ))
        rows.append(out)
    return rows


def build(target: Path) -> Path:
    iconset = target.with_suffix(".iconset")
    iconset.mkdir(parents=True, exist_ok=True)
    drawn: dict[int, bytes] = {}
    for size, name in ICONSET:
        if size not in drawn:
            drawn[size] = _png(size, _draw(size))
        (iconset / name).write_bytes(drawn[size])
    subprocess.run(
        ["iconutil", "-c", "icns", str(iconset), "-o", str(target)], check=True
    )
    for leftover in iconset.iterdir():
        leftover.unlink()
    iconset.rmdir()
    return target


if __name__ == "__main__":
    out = build(Path(sys.argv[1] if len(sys.argv) > 1 else "loca.icns"))
    print(f"wrote {out} ({out.stat().st_size} bytes)")
