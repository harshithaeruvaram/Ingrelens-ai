import time
from config import PROJECT_DIR
from modules.image_preprocessing import load_image_from_path
from modules.ocr_engine import read_label
from modules.text_cleaning import clean_text
from modules.ingredient_matching import match_ingredients

folder = PROJECT_DIR / "data" / "test_images"
files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
if not files:
    print("No images found in", folder)

for p in files:
    t = time.time()
    res = read_label(load_image_from_path(str(p)))
    matched = match_ingredients(clean_text(res["text"]))["matched"]
    print(f"\n=== {p.name}  ({time.time() - t:.0f}s)")
    print(f"best pass={res.get('pass_name')}  recognized={res.get('recognized')}  "
          f"heading={res.get('heading')}  conf={res['confidence']}")
    print("ingredients:", [m["name"] for m in matched])
    print("TEXT:", res["text"][:400].replace("\n", " | "))