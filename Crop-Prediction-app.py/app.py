import numpy as np
from flask import Flask, request, render_template, redirect, url_for, session, flash
import pickle
import os
import json
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from crop_database import get_crop_details

# Create Flask app
app = Flask(__name__)
app.secret_key = os.urandom(24)  # Secret key for session management

# Load model and label encoder
model = pickle.load(open("model.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

# User storage file
USERS_FILE = "users.json"

# Load users from file
def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, "r") as f:
            return json.load(f)
    return {}

# Save users to file
def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=4)

# Initialize default admin user if file doesn't exist
if not os.path.exists(USERS_FILE):
    users = {
        "admin": {
            "password": generate_password_hash("admin123"),
            "email": "admin@cropapp.com"
        }
    }
    save_users(users)

# Decorator to require login
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "logged_in" not in session:
            flash("Please log in to access this page.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function

@app.route("/")
def index():
    if "logged_in" in session:
        return redirect(url_for("home"))
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        users = load_users()
        
        if username in users and check_password_hash(users[username]["password"], password):
            session["logged_in"] = True
            session["username"] = username
            flash("Login successful! Welcome back.", "success")
            return redirect(url_for("home"))
        else:
            flash("Invalid username or password. Please try again.", "error")
    
    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        email = request.form.get("email")
        
        users = load_users()
        
        if username in users:
            flash("Username already exists. Please choose another.", "error")
        elif len(password) < 6:
            flash("Password must be at least 6 characters long.", "error")
        else:
            users[username] = {
                "password": generate_password_hash(password),
                "email": email
            }
            save_users(users)
            flash("Registration successful! Please log in.", "success")
            return redirect(url_for("login"))
    
    return render_template("register.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out successfully.", "info")
    return redirect(url_for("login"))

@app.route("/home")
@login_required
def home():
    return render_template("index.html", username=session.get("username"))

@app.route("/predict", methods=["POST"])
@login_required
def predict():
    try:
        # Convert form inputs to floats
        float_features = [float(x) for x in request.form.values()]
        features = [np.array(float_features)]

        # Make prediction
        prediction = model.predict(features)
        crop_name = le.inverse_transform(prediction)[0]  # Decode label number to crop name
        
        # Get detailed crop information
        crop_details = get_crop_details(crop_name)
        
        # Store input values for display
        input_values = {
            "Nitrogen": request.form.get("Nitrogen"),
            "Phosphorus": request.form.get("Phosphorus"),
            "Potassium": request.form.get("Potassium"),
            "temperature": request.form.get("temperature"),
            "humidity": request.form.get("humidity"),
            "pH": request.form.get("pH"),
            "rainfall": request.form.get("rainfall")
        }

        return render_template(
            "index.html",
            username=session.get("username"),
            crop_name=crop_name,
            crop_details=crop_details,
            input_values=input_values,
            prediction_text=f"🌾 Recommended Crop: {crop_name.capitalize()}"
        )
    except Exception as e:
        return render_template(
            "index.html",
            username=session.get("username"),
            prediction_text=f"❌ Error: {str(e)}"
        )

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
