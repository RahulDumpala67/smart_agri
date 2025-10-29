
import os
import requests
import json
from flask import Flask, request, jsonify, render_template
from flask_sqlalchemy import SQLAlchemy
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.io as pio

app = Flask(__name__)

# --- 1. Weather API Configuration ---
WEATHER_API_KEY = "dbb4b604873a8a94f95204ac6bedf21a"

# --- 2. MySQL Database Configuration ---
app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+mysqlconnector://root:rahul%40123@localhost/smart_agri_db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Set Plotly default template
pio.templates.default = "plotly_white"

# --- 3. Database Table Models ---
class Prediction(db.Model):
    __tablename__ = 'predictions'
    id = db.Column(db.Integer, primary_key=True)
    city = db.Column(db.String(100))
    soil_type = db.Column(db.String(100))
    n = db.Column(db.Float)
    p = db.Column(db.Float)
    k = db.Column(db.Float)
    temperature = db.Column(db.Float)
    humidity = db.Column(db.Float)
    ph = db.Column(db.Float)
    avg_rainfall = db.Column(db.Float) # Storing the 'smart default' rainfall
    live_rainfall = db.Column(db.Float) # Storing the 'live' rainfall
    predicted_crop = db.Column(db.String(100))
    predicted_yield = db.Column(db.Float)
    predicted_income = db.Column(db.Float)
    alert_message = db.Column(db.String(255))

class Location(db.Model):
    __tablename__ = 'locations'
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), unique=True, nullable=False)
    soil_type = db.Column(db.String(100))
    n = db.Column(db.Float)
    p = db.Column(db.Float)
    k = db.Column(db.Float)
    temperature = db.Column(db.Float)
    humidity = db.Column(db.Float)
    ph = db.Column(db.Float)
    rainfall = db.Column(db.Float)


# --- 4. Load Your Trained ML Models ---
try:
    crop_model = joblib.load('crop_model.joblib')
    crop_model_columns = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    print("--- Crop Recommendation Model Loaded Successfully ---")
except Exception as e:
    print(f"--- Error loading Crop Model: {e} ---")
    crop_model = None

try:
    yield_model = joblib.load('yield_model.joblib')
    yield_model_columns = ['Annual_Rainfall', 'Fertilizer', 'Pesticide']
    print("--- Yield Prediction Model Loaded Successfully ---")
except Exception as e:
    print(f"--- Error loading Yield Model: {e} ---")
    yield_model = None
    
# --- 5. Price Database ---
# Estimated prices in INR per Tonne (for demo)
CROP_PRICE_DATA = {
    "rice": 19400, "maize": 18500, "chickpea": 51000, "kidneybeans": 60000,
    "pigeonpeas": 63000, "mothbeans": 72000, "mungbean": 72000, "blackgram": 63000,
    "lentil": 55000, "pomegranate": 70000, "banana": 15000, "mango": 40000,
    "grapes": 50000, "watermelon": 8000, "muskmelon": 18000, "apple": 80000,
    "orange": 25000, "papaya": 10000, "coconut": 30000, "cotton": 60000,
    "jute": 45000, "coffee": 150000, "groundnut": 55500, "jowar": 27380
}

# --- 6. Helper Functions for Real-Time Data ---

# Function 1: Geocoder API (Finds Lat/Lon/State)
def get_location_data(query_text):
    """
    Uses the OpenWeatherMap Geocoder API to find the official city, state, and country
    for any user-provided text (like a village or district name).
    """
    base_url = "http://api.openweathermap.org/geo/1.0/direct"
    params = {
        "q": f"{query_text},IN", # Query and limit to India
        "limit": 1,
        "appid": WEATHER_API_KEY
    }
    try:
        response = requests.get(base_url, params=params, timeout=5)
        response.raise_for_status()
        data = response.json()
        if not data:
            # API returned an empty list, meaning location not found
            return {"error": f"Location not found: {query_text}. Please try a nearby major city."}
        
        location = data[0]
        return {
            "city": location.get('name', query_text), # Official city name
            "state": location.get('state', ''),      # Official state name
            "lat": location.get('lat'),            # Get Latitude
            "lon": location.get('lon'),            # Get Longitude
            "error": None
        }
    except requests.exceptions.HTTPError as err:
        return {"error": f"HTTP error from geocoder: {err}"}
    except requests.exceptions.RequestException as e:
        return {"error": f"Could not connect to geocoder service: {e}"}


# Function 2: Weather API (Finds Temp/Humidity)
def get_weather_data(lat, lon):
    """
    Fetches live weather data from OpenWeatherMap using LATITUDE and LONGITUDE.
    """
    base_url = "http://api.openweathermap.org/data/2.5/weather"
    params = {
        "lat": lat,
        "lon": lon,
        "appid": WEATHER_API_KEY,
        "units": "metric"
    }
    try:
        response = requests.get(base_url, params=params, timeout=5)
        response.raise_for_status()
        data = response.json()
        rainfall = data.get('rain', {}).get('1h', 0) 
        return {
            "temperature": data['main']['temp'],
            "humidity": data['main']['humidity'],
            "live_rainfall": rainfall,
            "error": None
        }
    except requests.exceptions.HTTPError as err:
        if response.status_code == 404: return {"error": f"City not found by lat/lon."} # Should not happen
        if response.status_code == 401: return {"error": "Invalid API key."}
        return {"error": f"HTTP error: {err}"}
    except requests.exceptions.RequestException as e:
        return {"error": f"Could not connect to weather service: {e}"}

# Function 3: Our "Soil API" (Smart Default Function)
def get_regional_data(city_name, state_name=""):
    """
    Returns 'smart default' soil and rainfall data.
    This is our "Soil API" based on state-level agricultural profiles.
    """
    city_lower = city_name.lower()
    state_lower = state_name.lower()
    
    # South
    if any(c in city_lower for c in ["visakhapatnam", "vizag", "kakinada", "rajahmundry", "amalapuram", "godavari"]) and "andhra pradesh" in state_lower:
        # Coastal & Godavari Delta (Alluvial Soil)
        return {"soil_type": "Coastal Alluvial", "N": 75, "P": 45, "K": 40, "ph": 6.5, "avg_rainfall": 1200, "fertilizer": 115, "pesticide": 28}
    if any(c in city_lower for c in ["nellore", "ongole", "guntur", "buchi", "vijayawada", "kurnool", "anantapur"]) or "andhra pradesh" in state_lower:
        # South AP / Rayalaseema (Red Loamy)
        return {"soil_type": "Red Loamy", "N": 85, "P": 40, "K": 40, "ph": 6.8, "avg_rainfall": 750, "fertilizer": 110, "pesticide": 25}
    if any(c in city_lower for c in ["hyderabad", "warangal", "secunderabad"]) or "telangana" in state_lower:
        return {"soil_type": "Red Sandy Loam", "N": 75, "P": 35, "K": 38, "ph": 6.7, "avg_rainfall": 850, "fertilizer": 105, "pesticide": 24}
    if any(c in city_lower for c in ["bengaluru", "bangalore", "mysore", "hubli"]) or "karnataka" in state_lower:
        return {"soil_type": "Red Loam (Karnataka)", "N": 80, "P": 38, "K": 42, "ph": 6.5, "avg_rainfall": 900, "fertilizer": 112, "pesticide": 23}
    if any(c in city_lower for c in ["chennai", "coimbatore", "madurai"]) or "tamil nadu" in state_lower:
        return {"soil_type": "Red Sandy (Tamil Nadu)", "N": 78, "P": 36, "K": 35, "ph": 6.3, "avg_rainfall": 1000, "fertilizer": 108, "pesticide": 26}
    if "kerala" in state_lower:
         return {"soil_type": "Laterite (Kerala)", "N": 70, "P": 30, "K": 35, "ph": 5.5, "avg_rainfall": 2900, "fertilizer": 125, "pesticide": 32}

    # West
    if any(c in city_lower for c in ["mumbai", "goa", "pune", "panaji"]) or "maharashtra" in state_lower or "goa" in state_lower:
        return {"soil_type": "Coastal Alluvial", "N": 22, "P": 55, "K": 35, "ph": 6.0, "avg_rainfall": 2000, "fertilizer": 130, "pesticide": 30}
    if any(c in city_lower for c in ["nagpur", "bhopal", "indore"]) or "madhya pradesh" in state_lower:
        return {"soil_type": "Black (Cotton Soil)", "N": 15, "P": 20, "K": 30, "ph": 7.1, "avg_rainfall": 1000, "fertilizer": 100, "pesticide": 20}
    if any(c in city_lower for c in ["ahmedabad", "surat", "rajkot"]) or "gujarat" in state_lower:
        return {"soil_type": "Sandy Loam (Gujarat)", "N": 70, "P": 30, "K": 38, "ph": 7.2, "avg_rainfall": 650, "fertilizer": 100, "pesticide": 22}

    # North
    if any(c in city_lower for c in ["delhi", "new delhi", "lucknow", "kanpur"]) or "uttar pradesh" in state_lower or "delhi" in state_lower:
        return {"soil_type": "Alluvial (Indo-Gangetic)", "N": 95, "P": 45, "K": 50, "ph": 7.0, "avg_rainfall": 700, "fertilizer": 120, "pesticide": 20}
    if any(c in city_lower for c in ["jaipur", "jodhpur", "bikaner"]) or "rajasthan" in state_lower:
        return {"soil_type": "Desert Soil (Arid)", "N": 20, "P": 15, "K": 25, "ph": 7.5, "avg_rainfall": 300, "fertilizer": 80, "pesticide": 18}
    if any(c in city_lower for c in ["amritsar", "ludhiana", "chandigarh"]) or "punjab" in state_lower or "haryana" in state_lower:
        return {"soil_type": "Alluvial (Punjab/Haryana)", "N": 100, "P": 50, "K": 55, "ph": 7.3, "avg_rainfall": 600, "fertilizer": 130, "pesticide": 21}
    if "himachal pradesh" in state_lower or "uttarakhand" in state_lower:
        return {"soil_type": "Mountain Soil", "N": 60, "P": 25, "K": 30, "ph": 6.0, "avg_rainfall": 1200, "fertilizer": 90, "pesticide": 15}
    if "jammu and kashmir" in state_lower or "ladakh" in state_lower:
        return {"soil_type": "Mountain Soil (Cold Arid)", "N": 50, "P": 20, "K": 25, "ph": 6.8, "avg_rainfall": 100, "fertilizer": 70, "pesticide": 10}

    # East
    if any(c in city_lower for c in ["kolkata", "patna", "howrah"]) or "west bengal" in state_lower or "bihar" in state_lower:
        return {"soil_type": "Alluvial (Clayey)", "N": 80, "P": 38, "K": 42, "ph": 6.5, "avg_rainfall": 1500, "fertilizer": 110, "pesticide": 25}
    if any(c in city_lower for c in ["bhubaneswar", "cuttack", "puri"]) or "odisha" in state_lower:
        return {"soil_type": "Laterite Soil", "N": 40, "P": 20, "K": 30, "ph": 5.8, "avg_rainfall": 1400, "fertilizer": 95, "pesticide": 27}
    if "assam" in state_lower or "arunachal pradesh" in state_lower or "meghalaya" in state_lower or "nagaland" in state_lower or "manipur" in state_lower or "mizoram" in state_lower or "tripura" in state_lower:
        return {"soil_type": "Laterite (North-East)", "N": 65, "P": 30, "K": 35, "ph": 5.5, "avg_rainfall": 2500, "fertilizer": 100, "pesticide": 28}
    
    # UTs
    if "puducherry" in state_lower:
        return {"soil_type": "Coastal Alluvial", "N": 75, "P": 35, "K": 38, "ph": 6.7, "avg_rainfall": 1300, "fertilizer": 105, "pesticide": 24}
    if "andaman and nicobar" in state_lower:
        return {"soil_type": "Coastal Sandy", "N": 20, "P": 10, "K": 15, "ph": 6.0, "avg_rainfall": 3000, "fertilizer": 80, "pesticide": 25}

    # Generic default for any other city
    return {"soil_type": "Standard Loam", "N": 90, "P": 42, "K": 43, "ph": 6.5, "avg_rainfall": 800, "fertilizer": 115, "pesticide": 22}


# --- 7. Main Application Routes ---

@app.route('/', methods=['GET', 'POST'])
def home():
    context = {"city": "", "prediction_text": "", "yield_text": "", "income_text": "", "alert_text": "", "alert_category": "info", "live_data": None}

    if request.method == 'POST':
        city_input = request.form.get('city_name') # User's raw input
        context['city'] = city_input
        
        if not city_input:
            context.update({'alert_text': "Please enter a location name.", 'alert_category': "danger"})
            return render_template('index.html', **context)

        # 1. NEW STEP: Geocode the user's input
        location_data = get_location_data(city_input)
        if location_data.get('error'):
            context.update({'alert_text': location_data['error'], 'alert_category': "danger"})
            return render_template('index.html', **context)
            
        # Get the official city/state names
        official_city = location_data.get('city')
        official_state = location_data.get('state')
        lat = location_data.get('lat')
        lon = location_data.get('lon')

        # 2. Fetch live and regional data (USING OFFICIAL NAMES)
        weather_data = get_weather_data(lat, lon) # Now uses Lat/Lon
        if weather_data.get('error'):
            context.update({'alert_text': weather_data['error'], 'alert_category': "danger"})
            return render_template('index.html', **context)
        
        regional_data = get_regional_data(official_city, official_state) # Now passes state too
        
        # 3. Combine all data
        try:
            crop_input_data = {
                'N': regional_data['N'],
                'P': regional_data['P'],
                'K': regional_data['K'],
                'temperature': weather_data['temperature'],
                'humidity': weather_data['humidity'],
                'ph': regional_data['ph'],
                'rainfall': regional_data['avg_rainfall'] # Use avg rainfall for crop model
            }
            crop_input_df = pd.DataFrame([crop_input_data], columns=crop_model_columns)

            yield_input_data = {
                'Annual_Rainfall': regional_data['avg_rainfall'],
                'Fertilizer': regional_data['fertilizer'],
                'Pesticide': regional_data['pesticide']
            }
            yield_input_df = pd.DataFrame([yield_input_data], columns=yield_model_columns)

        except Exception as e:
            context.update({'alert_text': f"Error processing input: {e}", 'alert_category': "danger"})
            return render_template('index.html', **context)

        # 3. Run Predictions
        predicted_crop = "N/A"
        predicted_yield = 0.0
        predicted_income = 0.0
        
        if crop_model:
            predicted_crop = crop_model.predict(crop_input_df)[0]
        else:
            context.update({'alert_text': "Crop model not loaded.", 'alert_category': "danger"})
            return render_template('index.html', **context)

        if yield_model:
            # Handle cases where model might predict a negative yield
            predicted_yield = max(0, yield_model.predict(yield_input_df)[0])
            predicted_yield = round(predicted_yield, 2) # Round to 2 decimal places
        
        # 4. Calculate Income
        crop_price = CROP_PRICE_DATA.get(predicted_crop.lower(), 0)
        predicted_income = predicted_yield * crop_price
        predicted_income = round(predicted_income, 2)

        # 5. Generate Alerts
        alert, alert_category = "Conditions seem optimal. No critical alerts.", "success"
        if weather_data['live_rainfall'] == 0:
             alert, alert_category = "No live rainfall detected. Monitor irrigation needs.", "warning"
        if predicted_yield < 5: # Example threshold for low yield
             alert, alert_category = f"Warning: Predicted yield ({predicted_yield} T/acre) is low.", "warning"

        # 6. Log Prediction to MySQL
        try:
            new_log = Prediction(
                city=city_input.capitalize(), # Log what the user typed
                soil_type=regional_data['soil_type'],
                n=regional_data['N'],
                p=regional_data['P'],
                k=regional_data['K'],
                temperature=weather_data['temperature'],
                humidity=weather_data['humidity'],
                ph=regional_data['ph'],
                avg_rainfall=regional_data['avg_rainfall'],
                live_rainfall=weather_data['live_rainfall'],
                predicted_crop=predicted_crop,
                predicted_yield=predicted_yield,
                predicted_income=predicted_income,
                alert_message=alert
            )
            db.session.add(new_log)
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            print(f"--- Database logging error: {e} ---")

        # 7. Send all data back to the user
        context['prediction_text'] = f"Recommended Crop: {predicted_crop.capitalize()}"
        context['yield_text'] = f"Predicted Yield: {predicted_yield} T/acre"
        context['income_text'] = f"Estimated Income: ₹{predicted_income:,.2f}"
        context['alert_text'] = alert
        context['alert_category'] = alert_category
        context['live_data'] = {
            "Location": f"{official_city}, {official_state}", # Show official location
            "Live Temp (°C)": weather_data['temperature'],
            "Live Humidity (%)": weather_data['humidity'],
            "Live Rainfall (1h)": f"{weather_data['live_rainfall']} mm",
            "Assumed Soil": regional_data['soil_type'],
            "Assumed N": regional_data['N'],
            "Assumed P": regional_data['P'],
            "Assumed K": regional_data['K'],
            "Assumed pH": regional_data['ph'],
            "Avg Rainfall (mm)": regional_data['avg_rainfall']
        }

    return render_template('index.html', **context)


@app.route('/dashboard')
def dashboard():
    try:
        # Get all predictions, ordered by most recent first
        predictions = Prediction.query.order_by(Prediction.id.desc()).all()
    except Exception as e:
        print(f"--- Dashboard error: {e} ---")
        return render_template('dashboard.html', chart_html=f"<p class='text-center text-red-500'>Error loading dashboard: {e}</p>", predictions=[])

    if not predictions:
        chart_html = "<p class='text-center text-gray-500'>No prediction data yet. Make a prediction first!</p>"
        return render_template('dashboard.html', chart_html=chart_html, predictions=[]) 
        
    # --- Create Plotly Chart ---
    df = pd.DataFrame([
        {'Crop': p.predicted_crop.capitalize(), 'Income': p.predicted_income, 'City': p.city, 'Yield': p.predicted_yield}
        for p in predictions
    ])
    
    # Group by crop and sum the income for a cleaner bar chart
    df_grouped = df.groupby('Crop')['Income'].sum().reset_index()
    
    fig_income = px.bar(
        df_grouped, 
        x='Crop', 
        y='Income',
        title='Total Estimated Income by Crop (All Predictions)',
        color='Crop',
        hover_data=['Income']
    )
    fig_income.update_layout(xaxis_title="Crop", yaxis_title="Total Estimated Income (INR)")
    
    chart_html = fig_income.to_html(full_html=False, include_plotlyjs='cdn')

    # Pass BOTH the chart and the raw prediction data (most recent first) to the template
    return render_template('dashboard.html', chart_html=chart_html, predictions=predictions)


# --- 8. Run the Application ---
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)

