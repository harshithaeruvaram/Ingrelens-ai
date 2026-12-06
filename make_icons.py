from PIL import Image, ImageDraw, ImageFont
from config import FRONTEND_DIR

GREEN = (27, 127, 75)
OUT = FRONTEND_DIR / "icons"
OUT.mkdir(parents=True, exist_ok=True)


def make(size, name, rounded, text_scale):
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0) if rounded else GREEN + (255,))
    d = ImageDraw.Draw(img)
    if rounded:
        d.rounded_rectangle([0, 0, size - 1, size - 1], radius=int(size * 0.22), fill=GREEN)
    font = ImageFont.load_default(size=int(size * text_scale))
    d.text((size / 2, size / 2), "IL", fill="white", font=font, anchor="mm")
    img.save(OUT / name)


make(192, "icon-192.png", True, 0.40)
make(512, "icon-512.png", True, 0.40)
make(512, "icon-maskable-512.png", False, 0.30)
print("Icons created in", OUT)