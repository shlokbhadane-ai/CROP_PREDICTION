# model.py

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# 1️⃣ Load the dataset
data = pd.read_csv('Dataset/Crop_recommendation.csv')

# 2️⃣ Separate features and labels
X = data.drop(columns=['label'])
y = data['label']

# 3️⃣ Encode crop names into numbers
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# 4️⃣ Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# 5️⃣ Create and train the Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42
)
model.fit(X_train, y_train)

# 6️⃣ Evaluate performance
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Model trained successfully with accuracy: {acc*100:.2f}%\n")
print("Classification Report:\n", classification_report(y_test, y_pred))

# 7️⃣ Save the trained model and label encoder
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(le, open("label_encoder.pkl", "wb"))

print("✅ model.pkl and label_encoder.pkl have been saved successfully.")
