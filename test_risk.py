from modules.text_cleaning import clean_text
from modules.ingredient_matching import match_ingredients
from modules.allergen_detection import detect_allergens
from modules.risk_assessment import assess_risk

RAW = """(Sugar; 'NGREDIENTS: Potato (80%) Edible Vegetable Oi PROPRIETARY FOOD lodised Salt, Maltodextrin Flavour Natural and Naturerdetical POTATO CHIPS (15.1) "Seasoning
/0.69)  Hydrolvsed Vegetable Protein; Wheat Vegetable OIl (Coconut oil) , Fiavour Enhancers (627,681J6 Fibre, Dextrose, Edible
As flavouring agent;
Contains Milk Solids. May contain Peanuts and Soy. Egg free."""

matched = match_ingredients(clean_text(RAW))["matched"]
print("INGREDIENTS:", [m["name"] for m in matched])

print("\nALLERGENS:")
for a in detect_allergens(RAW, matched):
    print(f"  {a['label']} - {a['level']} (trigger: {a['trigger']})")

r = assess_risk(matched)
print(f"\nSCORE: {r['safety_score']}/100 -> {r['risk_level']}")
print("WARNINGS:", r["warnings"])
print("TOP CONTRIBUTORS:")
for b in r["breakdown"][:5]:
    print(f"  {b['name']}: -{b['penalty']}")