import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
import os

# Load Dataset
data = pd.read_csv("dataset/traffic_data.csv")

# Input and Output
X = data[['hour', 'day', 'vehicle_count', 'average_speed']]
y = data['traffic_level']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Model
model = RandomForestClassifier(
    n_estimators=100, random_state=42
)

# Train Model
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Model Training Completed!")
print("Model Accuracy:", accuracy * 100, "%")

# Save Model
os.makedirs("model", exist_ok=True)

with open("model/traffic_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model Saved Successfully!")