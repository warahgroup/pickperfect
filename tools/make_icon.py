"""Draw the PickPerfect icon (PNG + multi-size ICO)."""

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "src" / "pickperfect" / "app" / "assets"


def draw(size: int) -> Image.Image:
    s = size * 4
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    r = int(s * 0.22)
    # violet gradient square
    grad = Image.new("RGBA", (s, s))
    gd = ImageDraw.Draw(grad)
    for y in range(s):
        t = y / s
        c = (int(124 + (92 - 124) * t), int(92 + (64 - 92) * t), int(255 + (220 - 255) * t), 255)
        gd.line([(0, y), (s, y)], fill=c)
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, s - 1, s - 1], r, fill=255)
    im.paste(grad, (0, 0), mask)
    # photo frame
    m = int(s * 0.2)
    d.rounded_rectangle([m, int(s * 0.26), s - m, s - int(s * 0.26)], int(s * 0.06), outline=(255, 255, 255, 235), width=int(s * 0.05))
    # check mark
    w = int(s * 0.07)
    pts = [(s * 0.34, s * 0.52), (s * 0.46, s * 0.63), (s * 0.68, s * 0.40)]
    d.line(pts, fill=(255, 255, 255, 255), width=w, joint="curve")
    for x, y in (pts[0], pts[2]):
        d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=(255, 255, 255, 255))
    return im.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    big = draw(256)
    big.save(OUT / "icon.png")
    big.save(OUT / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("icon written to", OUT)
