"""Рендерит вывод demo.py в PNG-скриншоты «терминала» (тёмная тема)."""
import os
import textwrap

import matplotlib
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = os.path.join(
    matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSansMono.ttf"
)

WIDTH_CHARS = 96
FONT_SIZE = 17
PAD = 26
BG = (24, 26, 33)
FG = (212, 216, 224)
HEADER_FG = (126, 231, 165)
TITLE_BG = (45, 48, 60)

with open("demo_output.txt", encoding="utf-8") as f:
    raw = f.read().splitlines()

# Разбиваем вывод на 3 части: заголовок+звенья 1-2, звено 3, звено 4
idx3 = next(i for i, l in enumerate(raw) if l.startswith("ЗВЕНО 3/4"))
idx4 = next(i for i, l in enumerate(raw) if l.startswith("ЗВЕНО 4/4"))
parts = [
    ("01_zveno_1_2_analiz_i_instrumenty", raw[: idx3 - 1]),
    ("02_zveno_3_realizaciya", raw[idx3 - 1: idx4 - 1]),
    ("03_zveno_4_proverka", raw[idx4 - 1:]),
]

os.makedirs("screenshots", exist_ok=True)
font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
font_b = ImageFont.truetype(
    os.path.join(os.path.dirname(FONT_PATH), "DejaVuSansMono-Bold.ttf"), FONT_SIZE
)
line_h = FONT_SIZE + 7
char_w = font.getlength("A")

for name, lines in parts:
    wrapped = []
    for line in lines:
        if len(line) <= WIDTH_CHARS:
            wrapped.append(line)
        else:
            wrapped.extend(
                textwrap.wrap(
                    line, WIDTH_CHARS, subsequent_indent="    ",
                    replace_whitespace=False,
                ) or [""]
            )
    w = int(PAD * 2 + char_w * WIDTH_CHARS)
    h = PAD * 2 + line_h * (len(wrapped) + 1) + 34
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    # «панель заголовка» окна терминала
    d.rectangle([0, 0, w, 34], fill=TITLE_BG)
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([14 + i * 22, 11, 26 + i * 22, 23], fill=c)
    d.text((w // 2 - 160, 8), "python demo.py — Помощник бухгалтера",
           font=font, fill=(160, 165, 178))
    y = 34 + PAD
    for line in wrapped:
        if line.startswith("ЗВЕНО") or set(line) == {"="}:
            d.text((PAD, y), line, font=font_b, fill=HEADER_FG)
        else:
            d.text((PAD, y), line, font=font, fill=FG)
        y += line_h
    out = os.path.join("screenshots", f"{name}.png")
    img.save(out)
    print("saved", out, img.size)
