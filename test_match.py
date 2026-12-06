from modules.text_cleaning import clean_text
from modules.ingredient_matching import match_ingredients

RAW = """(Sugar; 'NGREDIENTS: Potato (80%) Edible Vegetable Oi PROPRIETARY FOOD lodised Salt, Maltodextrin Flavour Natural and Naturerdetical POTATO CHIPS (15.1) "Seasoning
/0.69)  Hydrolvsed Vegetable Protein; Wheat Vegetable OIl (Coconut oil) , Fiavour Enhancers (627,681J6 Fibre, Dextrose, Edible
As flavouring agent;"""

result = match_ingredients(clean_text(RAW))
for m in result["matched"]:
    extra = f"  [corrected from {m['corrected_from']}]" if "corrected_from" in m else ""
    code = f" (INS {m['code']})" if m["code"] else ""
    print(f"{m['name']}{code} | {m['kind']} | risk {m['risk']} | match {m['score']}%{extra}")
print("\nUNMATCHED:", result["unmatched_words"])