from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

DATABASE_URL = f"sqlite:///{BASE_DIR / 'ingrelens.db'}"

KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"
MODEL_DIR = BASE_DIR / "ml" / "model"
UPLOAD_DIR = PROJECT_DIR / "data" / "uploads"
FRONTEND_DIR = PROJECT_DIR / "frontend"

try:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    pass

MAX_IMAGE_MB = 8
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}