import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Load dataset and model
data = pd.read_csv("Dataset/Crop_recommendation.csv")
model = pickle.load(open("model.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

# ========================
# 1️⃣ Feature Importance
# ========================
importances = model.feature_importances_
features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']

plt.figure(figsize=(8, 5))
sns.barplot(x=importances, y=features, palette="viridis")
plt.title("🌾 Feature Importance in Random Forest Model")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# ========================
# 2️⃣ Crop Distribution
# ========================
plt.figure(figsize=(10, 5))
sns.countplot(y=data["label"], order=data["label"].value_counts().index, palette="crest")
plt.title("Crop Distribution in Dataset")
plt.xlabel("Count")
plt.ylabel("Crop Type")
plt.tight_layout()
plt.show()

# ========================
# 3️⃣ Correlation Heatmap
# ========================
plt.figure(figsize=(8, 6))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()

# ========================
# 4️⃣ Confusion Matrix (Test Evaluation)
# ========================
from sklearn.model_selection import train_test_split

X = data.iloc[:, :-1]
y = le.transform(data.iloc[:, -1])  # encode labels

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(cmap="Blues", xticks_rotation=90)
plt.title("Confusion Matrix of Crop Prediction Model")
plt.tight_layout()
plt.show()
