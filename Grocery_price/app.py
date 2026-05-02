from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("grocery_price_model.pkl")

# Define label encoders (must match your training encodings)
fat_type_map = {"Low Fat": 0, "Regular": 1}
category_map = {"Dairy": 0, "Soft Drinks": 1, "Meat": 2, "Fruits": 3, "Snack Foods": 4}
store_size_map = {"Small": 0, "Medium": 1, "High": 2}
city_type_map = {"Tier 1": 0, "Tier 2": 1, "Tier 3": 2}
store_type_map = {"Supermarket Type1": 0, "Supermarket Type2": 1, "Grocery Store": 2}

@app.route('/')
def home():
    return render_template('index.html')
@app.route('/predict', methods=['POST'])
def predict():
    try:
        weight = float(request.form['weight'])
        demand = float(request.form['demand'])
        fat_type = fat_type_map[request.form['fat_type']]
        category = category_map[request.form['category']]
        store_size = store_size_map[request.form['store_size']]
        city_type = city_type_map[request.form['city_type']]
        store_type = store_type_map[request.form['store_type']]
        base_mrp = float(request.form['price'])

        # Derived features (same as training)
        price_per_weight = base_mrp / weight
        demand_price_interaction = demand * base_mrp

        features = np.array([[weight, fat_type, demand, category, store_size,
                              city_type, store_type, base_mrp, price_per_weight, demand_price_interaction]])
        
        print(f"Features: {features}")
        print(f"Feature shape: {features.shape}")
        
        predicted_price = model.predict(features)[0]
        print(f"Raw prediction: {predicted_price}")

        lower_bound = base_mrp * 0.7     # 30% lower than MRP
        upper_bound = base_mrp * 1.3     # 30% higher than MRP

        adjusted_price = min(max(predicted_price, lower_bound), upper_bound)
        print(f"Adjusted price: {adjusted_price}")

        return render_template('result.html', predicted_price=adjusted_price)
    
    except Exception as e:
        return render_template('result.html', error=str(e))


if __name__ == "__main__":
    app.run(debug=True)
