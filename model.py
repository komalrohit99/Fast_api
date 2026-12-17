from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import sklearn
import joblib
import os

iris_data = load_iris()

# Split the dataset into training and testing sets
X = iris_data.data
y = iris_data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

# Create model directory
os.makedirs("model", exist_ok=True)

# Save model
joblib.dump(model, "model/iris_model.pkl")

print("Scikit-learn version:", sklearn.__version__)
print("Model saved successfully!")
