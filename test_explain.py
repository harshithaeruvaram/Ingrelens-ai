import json
from modules.text_cleaning import clean_text
from modules.ingredient_matching import match_ingredients
from modules.allergen_detection import detect_allergens
from modules.risk_assessment import assess_risk
from modules.personalization import personalize
from modules.explainability import explain

RAW = """(Sugar; 'NGREDIENTS: Potato (80%) Edible Vegetable Oi PROPRIETARY FOOD lodised Salt, Maltodextrin Flavour Natural and Naturerdetical POTATO CHIPS (15.1) "Seasoning
/0.69)  Hydrolvsed Vegetable Protein; Wheat Vegetable OIl (Coconut oil) , Fiavour Enhancers (627,681J6 Fibre, Dextrose, Edible
As flavouring agent;
Contains Milk Solids. May contain Peanuts and Soy. Egg free."""

profile = {"age_group": "child", "health_conditions": ["Diabetes", "high blood pressure"],
           "allergies": ["peanut"], "dietary_preference": "vegetarian"}

matched = match_ingredients(clean_text(RAW))["matched"]
allergens = detect_allergens(RAW, matched)
risk = assess_risk(matched)
personal = personalize(profile, matched, allergens, risk, RAW)
result = explain(matched, risk, personal)

print(result["summary"])
print("\nML:", json.dumps(result["ml"], indent=2))
print("\nRULE REASONS:", result["rule_reasons"])