
from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load trained model only once when application starts
MODEL_PATH = os.path.join("model", "model.joblib")
model_bundle = joblib.load(MODEL_PATH)

model = model_bundle["model"]
feature_columns = model_bundle["feature_columns"]
model_name = model_bundle["model_name"]

test_accuracy = model_bundle["test_accuracy"]
test_macro_f1 = model_bundle["test_macro_f1"]

# Accepted input ranges based on the UCI Auto MPG dataset
input_ranges = {
    "displacement": (68, 455),
    "cylinders": (3, 8),
    "horsepower": (46, 230),
    "weight": (1613, 5140),
    "acceleration": (8, 24.8),
    "model_year": (70, 82)
}

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None
    submitted_values = {}

    if request.method == "POST":

        try:
            values = []

            for feature in feature_columns:

                raw_value = request.form.get(feature, "").strip()

                if not raw_value:
                    raise ValueError(f"{feature.replace('_', ' ').title()} is required.")

                value = float(raw_value)

                minimum, maximum = input_ranges[feature]

                if value < minimum or value > maximum:
                    raise ValueError(
                        f"{feature.replace('_', ' ').title()} must be between "
                        f"{minimum} and {maximum}."
                    )

                if feature in ["cylinders", "model_year"] and not value.is_integer():
                    raise ValueError(
                        f"{feature.replace('_', ' ').title()} must be a whole number."
                    )

                values.append(value)
                submitted_values[feature] = value

            input_data = np.array([values])

            predicted_class = model.predict(input_data)[0]

            prediction = predicted_class

        except ValueError as e:
            error = str(e)

        except Exception as e:
             print("PREDICTION ERROR:", repr(e))
             error = str(e)
    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        submitted_values=submitted_values,
        model_name=model_name,
        test_accuracy=round(test_accuracy * 100, 2),
        test_macro_f1=round(test_macro_f1 * 100, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)
