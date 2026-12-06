import sys
import cv2
from modules.image_preprocessing import load_image_from_path, preprocess
from modules.ocr_engine import extract_text

path = sys.argv[1]
img = load_image_from_path(path)
processed = preprocess(img)
cv2.imwrite("processed_preview.jpg", processed)

result = extract_text(processed)
print("\n===== OCR TEXT =====")
print(result["text"])
print("\nConfidence:", result["confidence"])