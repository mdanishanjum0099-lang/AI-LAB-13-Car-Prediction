
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report


# 1. Load dataset
DATA_PATH = os.path.join("data", "auto_mpg.csv")

df = pd.read_csv(DATA_PATH)

# 2. Prepare numerical columns
feature_columns = [
    "displacement",
    "cylinders",
    "horsepower",
    "weight",
    "acceleration",
    "model_year"
]

for column in feature_columns + ["mpg"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna(subset=["mpg"])

# 3. Convert MPG into classification categories
def classify_mpg(mpg):
    if mpg <= 20:
        return "Low"
    elif mpg <= 30:
        return "Medium"
    else:
        return "High"


df["fuel_category"] = df["mpg"].apply(classify_mpg)

X = df[feature_columns]
y = df["fuel_category"]

# 4. Split data into training, validation and testing sets
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("Dataset Split:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# 5. Create Decision Tree pipeline
decision_tree = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ))
])

# 6. Create KNN pipeline
knn = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", KNeighborsClassifier(n_neighbors=5))
])

# 7. Train both models
print("\nTraining Decision Tree...")
decision_tree.fit(X_train, y_train)

print("Training KNN...")
knn.fit(X_train, y_train)

# 8. Compare models using validation data
models = {
    "Decision Tree Classifier": decision_tree,
    "KNN Classifier": knn
}

results = {}

print("\nValidation Results:")

for name, model in models.items():
    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(y_val, predictions, average="macro")

    results[name] = {
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }

    print(f"\n{name}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1: {macro_f1 * 100:.2f}%")

# 9. Select best model using validation accuracy
selected_name = max(
    results,
    key=lambda name: results[name]["accuracy"]
)

selected_model = models[selected_name]

print("\nSelected Model:", selected_name)

# 10. Evaluate selected model on reserved test set
test_predictions = selected_model.predict(X_test)

test_accuracy = accuracy_score(y_test, test_predictions)
test_macro_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro"
)

print("\nHeld-out Test Results:")
print(f"Accuracy: {test_accuracy * 100:.2f}%")
print(f"Macro F1: {test_macro_f1 * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, test_predictions))

# 11. Save trained model and required information
model_bundle = {
    "model": selected_model,
    "model_name": selected_name,
    "feature_columns": feature_columns,
    "class_labels": ["Low", "Medium", "High"],
    "test_accuracy": test_accuracy,
    "test_macro_f1": test_macro_f1,
    "target_definition": {
        "Low": "MPG <= 20",
        "Medium": "20 < MPG <= 30",
        "High": "MPG > 30"
    }
}

os.makedirs("model", exist_ok=True)

joblib.dump(model_bundle, "model/model.joblib")

print("\nModel saved successfully at model/model.joblib")
