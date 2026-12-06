import json
from modules.text_cleaning import clean_text
from modules.ingredient_extraction import extract_ingredients

RAW = """(Sugar; 'NGREDIENTS: Potato (80%) Edible Vegetable Oi PROPRIETARY FOOD lodised Salt, Maltodextrin Flavour Natural and Naturerdetical POTATO CHIPS (15.1) "Seasoning
/0.69)  Hydrolvsed Vegetable Protein; Wheat Vegetable OIl (Coconut oil) , Fiavour Enhancers (627,681J6 Fibre, Dextrose, Edible
As flavouring agent;"""

clean = clean_text(RAW)
print("CLEAN:\n", clean, "\n")

result = extract_ingredients(clean)
print("INGREDIENTS:", result["ingredients"])
print("ADDITIVE CODES:", result["additive_codes"])
print("\nITEMS:")
print(json.dumps(result["items"], indent=2))