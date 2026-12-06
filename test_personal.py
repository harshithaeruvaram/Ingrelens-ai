from modules.text_cleaning import clean_text
from modules.ingredient_matching import match_ingredients
from modules.allergen_detection import detect_allergens
from modules.risk_assessment import assess_risk
from modules.personalization import personalize

RAW = """(Sugar; 'NGREDIENTS: Potato (80%) Edible Vegetable Oi PROPRIETARY FOOD lodised Salt, Maltodextrin Flavour Natural and Naturerdetical POTATO CHIPS (15.1) "Seasoning
/0.69)  Hydrolvsed Vegetable Protein; Wheat Vegetable OIl (Coconut oil) , Fiavour Enhancers (627,681J6 Fibre, Dextrose, Edible
As flavouring agent;
Contains Milk Solids. May contain Peanuts and Soy. Egg free."""

matched = match_ingredients(clean_text(RAW))["matched"]
allergens = detect_allergens(RAW, matched)
risk = assess_risk(matched)

profiles = {
    "A: child, diabetes + BP, peanut allergy, vegetarian": {
        "age_group": "child", "health_conditions": ["Diabetes", "high blood pressure"],
        "allergies": ["peanut"], "dietary_preference": "vegetarian"},
    "B: adult, no conditions": {
        "age_group": "adult", "health_conditions": [], "allergies": [], "dietary_preference": "none"},
    "C: adult, milk allergy, vegan": {
        "age_group": "adult", "health_conditions": [], "allergies": ["milk"], "dietary_preference": "vegan"},
}

for name, p in profiles.items():
    r = personalize(p, matched, allergens, risk, RAW)
    print(f"\n=== {name}")
    print(f"General {r['base_score']} -> Personal {r['personal_score']} | {r['personal_level']} | {r['verdict']}")
    for a in r["alerts"]:
        print(f"  [{a['severity']}] {a['title']}")