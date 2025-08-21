# app.py
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import itertools
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori

app = Flask(__name__)

# -----------------------------
# 1. Load trained model & encoders
# -----------------------------
model = joblib.load("canteen_sales_model.pkl")
le_meal = joblib.load("label_encoder_meal.pkl")
le_gender = joblib.load("label_encoder_gender.pkl")

# -----------------------------
# 2. Weekly menu setup
# -----------------------------


weekly_menu = {
    "Monday": ["ပသျှူးထင်းကြော်", "ကြက်ကြော်", "ကြက်ချိုချဉ်", "ရခိုင်မုန့်တီ", "ထမင်းကြော်", "မုန့်ဟင်းခါး", "ထမင်းဖြူ", "Ready Made Noodle", "အသုပ်", "ကြက်ဉကြော်"],
    "Tuesday": ["ပန်းပွင့်ကြော်", "ကြက်ချိုအာလူး", "တရုတ်ထမင်းကြော်", "ခေါက်ဆွဲကြော်", "စမူဆာသုပ်", "ထမင်းကြော်", "ထမင်းဖြူ", "Ready Made Noodle", "အသုပ်", "ကြက်ဉကြော်"],
    "Wednesday": ["ကြက်ကုန်းဘောင်", "ကြက်ပင်စိမ်း", "ခေါက်ဆွဲကြော်", "ထမင်းကြော်", "ထမင်းဖြူ", "Ready Made Noodle", "အသုပ်", "ကြက်ဉကြော်"],
    "Thursday": ["ကြက်ဆီပြန်", "ကြက်ဉဟင်း", "မလေးရှားညှပ်ခေါက်ဆွဲ", "ထမင်းကြော်", "ထမင်းဖြူ", "Ready Made Noodle", "အသုပ်", "ကြက်ဉကြော်"],
    "Friday": ["ကြက်ကြော်", "ထမင်းကြော်", "အုန်းနို့ခေါက်ဆွဲ", "ထမင်းဖြူ", "Ready Made Noodle", "အသုပ်", "ကြက်ဉကြော်"],
    "Saturday": ["တုန်ယမ်းထမင်းကြော်", "ကြာဆံကြော်", "ထမင်းဖြူ", "Ready Made Noodle", "အသုပ်", "ကြက်ဉကြော်"],
    "Sunday": ["တရုတ်ထမင်းကြော်", "ကြက်ကြော်", "ရခိုင်မုန့်တီ", "ထမင်းဖြူ", "Ready Made Noodle", "အသုပ်", "ကြက်ဉကြော်"]
}



# -----------------------------
# 3. Safe prediction helper
# -----------------------------
def safe_predict(meal, gender):
    """
    Predict portions for a given meal and gender.
    Returns None if meal/gender not in the label encoder.
    """
    meal = str(meal).strip()
    gender = str(gender).strip()

    if meal not in le_meal.classes_ or gender not in le_gender.classes_:
        return None

    meal_enc = le_meal.transform([meal])[0]
    gender_enc = le_gender.transform([gender])[0]
    return model.predict([[meal_enc, gender_enc]])[0]


# -----------------------------
# 4. Top combos helper (handles nested arrays)
# -----------------------------
def top_pairs(baskets, gender, top_k=5):
    """
    baskets: list of dicts {"Gender": ..., "Basket": [...]} coming from Laravel
    gender: "Male" or "Female"
    """
    # Filter baskets for the given gender
    sub = []
    for b in baskets:
        if b.get("Gender") != gender:
            continue
        for basket in b.get("Basket", []):
            # Ensure each basket is a flat list of strings
            if isinstance(basket, list):
                sub.append([str(item) for item in basket])
            elif isinstance(basket, str):
                sub.append([basket])
            else:
                continue

    if not sub:
        return []

    # Use TransactionEncoder safely
    te = TransactionEncoder()
    te_ary = te.fit(sub).transform(sub)
    df = pd.DataFrame(te_ary, columns=te.columns_)

    freq = apriori(df, min_support=0.05, use_colnames=True)
    pairs = freq[freq['itemsets'].apply(lambda s: len(s) == 2)].copy()
    pairs['pair'] = pairs['itemsets'].apply(lambda s: " + ".join(sorted(list(s))))
    pairs['support_pct'] = (pairs['support'] * 100).round(1)
    pairs = pairs.sort_values('support', ascending=False).head(top_k)

    return pairs[['pair', 'support_pct']].to_dict(orient='records')


# -----------------------------
# 5. API Route
# -----------------------------
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    menu = data.get("menu", [])
    total_students = data.get("total_students", 220)
    gender_data = data.get("gender_data", [])  # historical baskets

    # Predict portions for menu
    predictions = []
    for meal in menu:
        pred = safe_predict(meal, "Male")  # use baseline Male
        if pred is not None:
            predictions.append({"Meal": meal, "Predicted Portions": round(pred)})

    # Scenario predictions
    scenarios = [
        {"Scenario": "Class Closed + No Class", "Factor": 0.25},
        {"Scenario": "Class Open + Morning", "Factor": 1.00},
        {"Scenario": "Class Open + Evening", "Factor": 0.90},
    ]
    total_mean = sum([p["Predicted Portions"] for p in predictions]) / len(predictions) if predictions else 0
    scenario_predictions = []
    for sc in scenarios:
        total_sales = total_mean * sc["Factor"] * 3  # 3 meals/person
        percent_students = (total_sales / total_students) * 100
        scenario_predictions.append({
            "Scenario": sc["Scenario"],
            "TotalPredictedSales": round(total_sales, 2),
            "PercentOfStudents": round(percent_students, 2)
        })

    # Top combos
    boys_top = top_pairs(gender_data, "Male")
    girls_top = top_pairs(gender_data, "Female")

    return jsonify({
        "scenario_predictions": scenario_predictions,
        "tomorrow_menu_predictions": predictions,
        "boys_top_combos": boys_top,
        "girls_top_combos": girls_top
    })

if __name__ == "__main__":
    app.run(debug=True)
