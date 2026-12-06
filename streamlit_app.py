import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))

import cv2
import plotly.graph_objects as go
import streamlit as st

from modules.allergen_detection import detect_allergens
from modules.explainability import explain, load_model
from modules.image_preprocessing import load_image_from_bytes
from modules.ingredient_matching import match_ingredients
from modules.ocr_engine import get_reader, read_label
from modules.personalization import personalize
from modules.risk_assessment import assess_risk
from modules.text_cleaning import clean_text, has_ingredient_heading

st.set_page_config(page_title="IngreLens AI", page_icon="🔍", layout="centered")

DISCLAIMER = ("IngreLens AI is an educational tool. Results are based on label text and a general "
              "knowledge base, not medical advice. Consult a doctor or dietitian for health decisions.")

COLORS = {"green": "#2e9e5b", "amber": "#e0a100", "orange": "#e8731a", "red": "#d64545", "grey": "#8a8f98"}
LEVEL_LABEL = {"contains": "🔴 Contains", "may_contain": "🟠 May contain", "possible": "⚪ Possible"}
AGE_LABELS = {"child": "Child (under 13)", "teen": "Teen (13-19)", "adult": "Adult (20-59)", "senior": "Senior (60+)"}
DIET_LABELS = {"none": "No restriction", "vegetarian": "Vegetarian",
               "vegetarian (eggs ok)": "Vegetarian (eggs ok)", "vegan": "Vegan"}
CONDITIONS = {"diabetes": "Diabetes", "hypertension": "High blood pressure",
              "heart": "Heart disease / cholesterol", "obesity": "Weight management", "gout": "Gout",
              "kidney": "Kidney disease", "asthma": "Asthma", "pku": "Phenylketonuria (PKU)",
              "celiac": "Celiac / gluten intolerance", "lactose": "Lactose intolerance"}
ALLERGIES = {"milk": "Milk", "peanut": "Peanut", "tree nut": "Tree nuts", "soy": "Soy",
             "gluten": "Gluten / wheat", "egg": "Egg", "fish": "Fish", "shellfish": "Shellfish",
             "sesame": "Sesame", "mustard": "Mustard", "sulphites": "Sulphites"}


@st.cache_resource(show_spinner="Loading AI models (the first start takes a minute or two)...")
def load_models():
    get_reader()
    load_model()
    return True


load_models()


def shrink(img, max_side=2600):
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def split_list(text):
    return [x.strip() for x in text.split(",") if x.strip()]


def risk_color(r):
    if r <= 2:
        return COLORS["green"]
    if r <= 4:
        return COLORS["amber"]
    if r <= 6:
        return COLORS["orange"]
    return COLORS["red"]


def assess_reliability(raw_text, matched):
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


def analyze_text(raw_text, profile):
    matching = match_ingredients(clean_text(raw_text))
    matched = matching["matched"]
    allergens = detect_allergens(raw_text, matched)
    risk = assess_risk(matched)
    personal = personalize(profile, matched, allergens, risk, raw_text)
    explanation = explain(matched, risk, personal)
    return {"ingredients": matched, "unmatched_words": matching["unmatched_words"],
            "allergens": allergens, "risk": risk, "personal": personal, "explanation": explanation,
            "reliability": assess_reliability(raw_text, matched)}


def draw_gauge(score, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
               "steps": [{"range": [0, 25], "color": "#f8d7d7"}, {"range": [25, 50], "color": "#fde3cf"},
                         {"range": [50, 75], "color": "#fff1c9"}, {"range": [75, 100], "color": "#d9f2e3"}]}))
    fig.update_layout(height=220, margin=dict(t=10, b=0, l=25, r=25))
    st.plotly_chart(fig, use_container_width=True)


def draw_bars(labels, values, colors):
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors))
    fig.update_layout(height=max(180, 38 * len(labels) + 50), margin=dict(t=10, b=30, l=10, r=10),
                      yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)


def render_results(res, has_profile, conf):
    p, r, ex, rel = res["personal"], res["risk"], res["explanation"], res["reliability"]
    low = rel["level"] == "low"

    if rel["level"] != "good":
        title = "Ingredient list not found." if low else "Ingredient list may be incomplete."
        st.warning(f"**{title}** {rel['reason']} Only {rel['recognized']} ingredient(s) recognized. "
                   "Take a clear, close photo of the panel that says 'Ingredients:', or correct the text below.")
    elif conf < 0.5:
        st.warning("**Low-confidence reading.** Check the text below and correct any mistakes.")

    if p["personal_score"] is None:
        st.info(ex["summary"])
        return

    hide = low and p["verdict"] != "Avoid"
    col = COLORS["grey"] if hide else COLORS.get(p["color"], COLORS["grey"])
    verdict = "Not enough data" if hide else p["verdict"]
    st.markdown(f"<h2 style='color:{col};margin-bottom:0'>{verdict}</h2>", unsafe_allow_html=True)
    if low:
        st.caption("Safety score hidden: not enough ingredients recognized." if hide
                   else "Based on the allergens found on the label. Safety score hidden: ingredient list not found.")
    else:
        extra = f" · general score {p['base_score']}/100" if has_profile else ""
        st.caption(p["personal_level"] + extra)
        draw_gauge(p["personal_score"], col)
        st.write(ex["summary"])

    if p["alerts"]:
        st.markdown("#### For you")
        for a in p["alerts"]:
            msg = f"**{a['title']}**  \n{a['message']}"
            if a["severity"] == "critical":
                st.error(msg)
            else:
                st.warning(msg)
    elif has_profile and not low:
        st.success("Nothing in this product conflicts with your profile.")
    if p.get("unrecognized_inputs"):
        st.info("We could not map these profile entries: " + ", ".join(p["unrecognized_inputs"]))

    st.markdown("#### Allergens")
    if res["allergens"]:
        st.write("  \n".join(f"{LEVEL_LABEL.get(a['level'], a['level'])} {a['label']}" for a in res["allergens"]))
    else:
        st.write("No common allergens detected.")

    if r["warnings"] and not low:
        st.markdown("#### General warnings")
        st.write("  \n".join("• " + w for w in r["warnings"]))

    st.markdown(f"#### Ingredients detected ({len(res['ingredients'])})")
    rows = [{"Ingredient": i["name"] + (f" (INS {i['code']})" if i["code"] else ""),
             "Type": i.get("type") or i["kind"], "Risk (0-10)": i["risk"], "Note": i["note"]}
            for i in res["ingredients"]]
    if rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)

    if not low:
        contrib = [b for b in r["breakdown"] if b["penalty"] > 0][:8]
        if contrib:
            st.markdown("#### What lowered the score")
            draw_bars([b["name"] for b in contrib], [b["penalty"] for b in contrib],
                      [risk_color(b["risk"]) for b in contrib])

        ml = ex.get("ml")
        if ml:
            st.markdown("#### Why the AI decided this")
            tail = (", matching the rule-based assessment." if ml.get("agrees_with_rules")
                    else f", which differs from the rule-based result ({r['risk_level']}).")
            st.write(f"The AI model classifies this product as **{ml['predicted_class']}** "
                     f"({round(ml['confidence'] * 100)}% confident){tail}")
            if ml["top_factors"]:
                draw_bars([f["label"] for f in ml["top_factors"]], [f["impact"] for f in ml["top_factors"]],
                          ["#3b7dd8" if f["impact"] >= 0 else "#9aa5ad" for f in ml["top_factors"]])
                st.caption(f"Blue bars push the model toward its decision, grey bars push away ({ml['method']}).")


def reanalyze():
    text = st.session_state.get("edit_text", "").strip()
    if text:
        if not has_ingredient_heading(text):
            text = "Ingredients: " + text
        st.session_state["analysis_text"] = text
        st.session_state["ocr_conf"] = 1.0


st.title("🔍 IngreLens AI")
tab_scan, tab_profile = st.tabs(["Scan", "My profile"])

with tab_profile:
    st.subheader("My health profile")
    st.caption("Used to personalize every scan. Nothing is saved on a server.")
    name = st.text_input("Name", key="p_name")
    age = st.selectbox("Age group", list(AGE_LABELS), index=2, format_func=AGE_LABELS.get, key="p_age")
    conds = st.multiselect("Health conditions", list(CONDITIONS), format_func=CONDITIONS.get, key="p_conds")
    cond_other = st.text_input("Other conditions (comma separated)", key="p_cond_other")
    allergies = st.multiselect("Allergies", list(ALLERGIES), format_func=ALLERGIES.get, key="p_allergies")
    allergy_other = st.text_input("Other allergies (comma separated)", key="p_allergy_other")
    diet = st.selectbox("Dietary preference", list(DIET_LABELS), format_func=DIET_LABELS.get, key="p_diet")

profile = {"name": name or "User", "age_group": age,
           "health_conditions": conds + split_list(cond_other),
           "allergies": allergies + split_list(allergy_other),
           "dietary_preference": diet}
has_profile = bool(name or conds or cond_other or allergies or allergy_other or diet != "none" or age != "adult")

with tab_scan:
    st.subheader("Scan a food label")
    st.caption("Upload (or take) a clear, close photo of the **ingredients list**.")
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"], key="uploader")
    with st.expander("📷 Use the camera instead"):
        cam = st.camera_input("Take a photo of the ingredient list", key="camera")
    source = cam or up
    if source is not None:
        st.image(source, caption="Selected image", use_container_width=True)

    if st.button("Analyze label", type="primary", disabled=source is None):
        try:
            img = load_image_from_bytes(source.getvalue())
        except ValueError as e:
            st.error(str(e))
            st.stop()
        with st.spinner("Reading the label... this can take up to a minute."):
            ocr = read_label(shrink(img))
        st.session_state["analysis_text"] = ocr["text"]
        st.session_state["edit_text"] = ocr["text"]
        st.session_state["ocr_conf"] = ocr["confidence"]

    text = st.session_state.get("analysis_text")
    if text is not None:
        result = analyze_text(text, profile)
        render_results(result, has_profile, st.session_state.get("ocr_conf", 1.0))

        st.markdown("#### Text read from the label")
        st.caption("Fix any mistakes, then press Re-analyze.")
        st.text_area("Label text", key="edit_text", height=160, label_visibility="collapsed")
        st.button("Re-analyze text", on_click=reanalyze)

        if result["unmatched_words"]:
            with st.expander("Words not recognized"):
                st.write(", ".join(result["unmatched_words"]))
        st.caption(DISCLAIMER)
