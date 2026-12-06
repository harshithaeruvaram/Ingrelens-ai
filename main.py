from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.orm import Session

from config import ALLOWED_EXTENSIONS, MAX_IMAGE_MB, FRONTEND_DIR
from database.database import Base, engine, get_db
from database import models, schemas
from modules.image_preprocessing import load_image_from_bytes
from modules.ocr_engine import read_label, get_reader
from modules.text_cleaning import clean_text, has_ingredient_heading
from modules.ingredient_matching import match_ingredients
from modules.allergen_detection import detect_allergens
from modules.risk_assessment import assess_risk
from modules.personalization import personalize
from modules.explainability import explain, load_model

Base.metadata.create_all(bind=engine)

DISCLAIMER = ("IngreLens AI is an educational tool. Results are based on label text and a general "
              "knowledge base, not medical advice. Consult a doctor or dietitian for health decisions.")

DEFAULT_PROFILE = {"age_group": "adult", "health_conditions": [], "allergies": [], "dietary_preference": "none"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_reader()   # load OCR model once at startup
    load_model()   # load ML model once at startup
    yield


app = FastAPI(title="IngreLens AI", lifespan=lifespan)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health():
    return {"status": "ok"}


# ---------------- profile ----------------
@app.post("/api/profile", response_model=schemas.ProfileOut)
def create_profile(data: schemas.ProfileCreate, db: Session = Depends(get_db)):
    user = models.UserProfile(**data.model_dump())
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@app.get("/api/profile/{user_id}", response_model=schemas.ProfileOut)
def get_profile(user_id: int, db: Session = Depends(get_db)):
    user = db.get(models.UserProfile, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="Profile not found")
    return user


@app.put("/api/profile/{user_id}", response_model=schemas.ProfileOut)
def update_profile(user_id: int, data: schemas.ProfileCreate, db: Session = Depends(get_db)):
    user = db.get(models.UserProfile, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="Profile not found")
    for k, v in data.model_dump().items():
        setattr(user, k, v)
    db.commit()
    db.refresh(user)
    return user


# ---------------- analysis ----------------
def _profile_for(db: Session, user_id: Optional[int]):
    if user_id is None:
        return dict(DEFAULT_PROFILE), False
    user = db.get(models.UserProfile, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="Profile not found")
    return {"name": user.name, "age_group": user.age_group,
            "health_conditions": user.health_conditions or [],
            "allergies": user.allergies or [],
            "dietary_preference": user.dietary_preference or "none"}, True


def assess_reliability(raw_text: str, matched: list) -> dict:
    n = sum(1 for m in matched if "additive_generic" not in m["tags"])
    heading = has_ingredient_heading(raw_text)
    if n < 3:
        reason = ("The ingredient list was not found in this photo." if not heading
                  else "Very few ingredients could be recognized.")
        return {"level": "low", "recognized": n, "reason": reason}
    if not heading:
        return {"level": "medium", "recognized": n,
                "reason": "The word 'Ingredients' was not found, so the list may be incomplete."}
    return {"level": "good", "recognized": n, "reason": ""}


def analyze_text(raw_text: str, profile: dict) -> dict:
    matching = match_ingredients(clean_text(raw_text))
    matched = matching["matched"]
    allergens = detect_allergens(raw_text, matched)
    risk = assess_risk(matched)
    personal = personalize(profile, matched, allergens, risk, raw_text)
    explanation = explain(matched, risk, personal)
    return {"ingredients": matched, "unmatched_words": matching["unmatched_words"],
            "allergens": allergens, "risk": risk, "personal": personal, "explanation": explanation,
            "reliability": assess_reliability(raw_text, matched)}


def _save(db: Session, user_id, raw_text: str, result: dict) -> int:
    personal = result["personal"]
    score = personal["personal_score"] if personal["personal_score"] is not None else result["risk"]["safety_score"]
    row = models.ScanHistory(
        user_id=user_id, raw_text=raw_text,
        ingredients=[i["name"] for i in result["ingredients"]],
        safety_score=score or 0,
        risk_level=personal["personal_level"],
        report=result,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row.id


@app.post("/api/scan")
def scan(file: UploadFile = File(...), user_id: Optional[int] = Form(None), db: Session = Depends(get_db)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type. Use: {', '.join(sorted(ALLOWED_EXTENSIONS))}")
    data = file.file.read()
    if len(data) > MAX_IMAGE_MB * 1024 * 1024:
        raise HTTPException(413, f"Image too large (max {MAX_IMAGE_MB} MB).")

    profile, has_profile = _profile_for(db, user_id)
    try:
        img = load_image_from_bytes(data)
    except ValueError as e:
        raise HTTPException(400, str(e))

    ocr = read_label(img)
    result = analyze_text(ocr["text"], profile)
    result["ocr"] = {"text": ocr["text"], "confidence": ocr["confidence"],
                     "low_confidence": ocr["confidence"] < 0.5 or len(result["ingredients"]) < 3,
                     "method": ocr.get("pass_name", "")}
    result["profile_used"] = has_profile
    result["disclaimer"] = DISCLAIMER
    result["scan_id"] = _save(db, user_id, ocr["text"], result)
    return result


class TextIn(BaseModel):
    text: str
    user_id: Optional[int] = None


@app.post("/api/analyze-text")
def analyze_edited_text(body: TextIn, db: Session = Depends(get_db)):
    """Re-run the analysis on text the user typed or corrected by hand."""
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "Text is empty.")
    if not has_ingredient_heading(text):
        text = "Ingredients: " + text   # typed text is the ingredient list by definition
    profile, has_profile = _profile_for(db, body.user_id)
    result = analyze_text(text, profile)
    result["ocr"] = {"text": body.text, "confidence": 1.0, "low_confidence": False, "method": "manual"}
    result["profile_used"] = has_profile
    result["disclaimer"] = DISCLAIMER
    result["scan_id"] = _save(db, body.user_id, text, result)
    return result


@app.get("/api/history")
def history(user_id: Optional[int] = None, limit: int = 50, db: Session = Depends(get_db)):
    q = db.query(models.ScanHistory)
    if user_id is not None:
        q = q.filter(models.ScanHistory.user_id == user_id)
    rows = q.order_by(models.ScanHistory.id.desc()).limit(limit).all()
    return [{"scan_id": r.id, "score": r.safety_score, "risk_level": r.risk_level,
             "ingredients": (r.ingredients or [])[:6], "created_at": r.created_at} for r in rows]


@app.get("/api/scan/{scan_id}")
def get_scan(scan_id: int, db: Session = Depends(get_db)):
    row = db.get(models.ScanHistory, scan_id)
    if not row:
        raise HTTPException(status_code=404, detail="Scan not found")
    return row.report


# must stay the LAST line: serves the PWA frontend
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")