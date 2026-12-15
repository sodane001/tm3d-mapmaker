"""アプリのアイコン（.ico）を描く: 斜めから見た街区とピン"""
import sys

from PIL import Image, ImageDraw


def draw(n=256):
    s = n / 256
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([8 * s, 8 * s, 248 * s, 248 * s], radius=52 * s, fill=(28, 44, 70, 255))
    # 地面（ひし形）
    d.polygon([(128 * s, 120 * s), (228 * s, 170 * s), (128 * s, 220 * s), (28 * s, 170 * s)], fill=(70, 150, 105, 255))
    d.line([(78 * s, 145 * s), (178 * s, 195 * s)], fill=(215, 220, 225, 255), width=max(1, int(7 * s)))
    d.line([(178 * s, 145 * s), (78 * s, 195 * s)], fill=(215, 220, 225, 255), width=max(1, int(7 * s)))

    def block(cx, cy, w, h, top, left, right):
        a = (cx, cy - h)
        d.polygon([(cx - w, cy - w / 2 - h), a, (cx + w, cy - w / 2 - h), (cx, cy - w - h)], fill=top)
        d.polygon([(cx - w, cy - w / 2 - h), (cx, cy - h), (cx, cy), (cx - w, cy - w / 2)], fill=left)
        d.polygon([(cx, cy - h), (cx + w, cy - w / 2 - h), (cx + w, cy - w / 2), (cx, cy)], fill=right)

    block(96 * s, 172 * s, 26 * s, 70 * s, (235, 238, 242, 255), (150, 165, 185, 255), (190, 202, 218, 255))
    block(150 * s, 186 * s, 24 * s, 42 * s, (235, 238, 242, 255), (150, 165, 185, 255), (190, 202, 218, 255))
    block(128 * s, 150 * s, 18 * s, 96 * s, (250, 250, 252, 255), (120, 150, 190, 255), (170, 195, 225, 255))
    # ピン
    d.ellipse([168 * s, 40 * s, 222 * s, 94 * s], fill=(235, 65, 55, 255))
    d.polygon([(172 * s, 80 * s), (218 * s, 80 * s), (195 * s, 124 * s)], fill=(235, 65, 55, 255))
    d.ellipse([186 * s, 58 * s, 204 * s, 76 * s], fill=(255, 255, 255, 255))
    return im


if __name__ == "__main__":
    big = draw(256)
    big.save(sys.argv[1], sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    if len(sys.argv) > 2:
        big.save(sys.argv[2])
