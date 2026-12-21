
# Car Fuel Efficiency Classifier

A Machine Learning based classification system that predicts a car's fuel efficiency category using its specifications.

## 1. Project Overview

This project uses supervised machine learning to classify a car into one of three fuel efficiency categories:

- Low
- Medium
- High

The system uses historical automobile data and compares two classification algorithms: Decision Tree and K-Nearest Neighbors (KNN).

A Flask web application allows users to enter car specifications and receive a predicted fuel efficiency category.

## 2. Dataset Information

**Dataset:** Auto MPG Dataset

**Source:** UCI Machine Learning Repository

**Dataset Link:** https://archive.ics.uci.edu/dataset/9/auto+mpg

**Records:** 398 automobiles

The dataset contains automobile specifications and their corresponding miles per gallon (MPG).

### Input Features

| Feature | Description |
|---|---|
| Displacement | Engine displacement in cubic inches |
| Cylinders | Number of engine cylinders |
| Horsepower | Engine horsepower |
| Weight | Vehicle weight in pounds |
| Acceleration | Acceleration time |
| Model Year | Automobile model year code |

The MPG column is used to create the target categories and is not provided as a model input.

### Missing Values

The horsepower feature contains missing values. Median imputation is used to handle missing numerical values.

## 3. Target Classification

The original MPG numerical values are converted into three categories:

| Category | MPG Range |
|---|---|
| Low | MPG <= 20 |
| Medium | 20 < MPG <= 30 |
| High | MPG > 30 |

These thresholds are defined for this project.

## 4. Data Preprocessing

The following preprocessing steps are applied:

1. Load the Auto MPG dataset.
2. Select six numerical input features.
3. Handle missing values using median imputation.
4. Convert MPG into three categorical classes.
5. Split the dataset into training, validation and testing sets.

### Dataset Split

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 60% | 238 |
| Validation | 20% | 80 |
| Testing | 20% | 80 |
| Total | 100% | 398 |

Random state: 42

Stratified splitting is used to preserve class proportions.

## 5. Machine Learning Algorithms

Two classification algorithms are trained and compared.

### Decision Tree Classifier

Decision Tree classifies data by applying feature-based conditions and splitting observations into smaller groups.

Configuration:
- Maximum depth: 5
- Random state: 42
- Median imputation

### K-Nearest Neighbors (KNN)

KNN predicts a category by examining the nearest training observations.

Configuration:
- Neighbors: 5
- Median imputation
- StandardScaler for feature scaling

## 6. Model Comparison

Both algorithms are evaluated on the same validation dataset.

| Model | Validation Accuracy | Macro F1 |
|---|---:|---:|
| Decision Tree | 83.75% | 83.36% |
| KNN | 76.25% | 75.60% |

### Selected Model

**Decision Tree Classifier**

Decision Tree was selected because it achieved higher validation accuracy and Macro F1 than KNN.

## 7. Held-out Test Evaluation

The selected Decision Tree model was evaluated on the reserved test dataset.

| Metric | Result |
|---|---:|
| Test Accuracy | 80.00% |
| Test Macro F1 | 79.82% |

The test dataset was kept separate from model training and validation.

## 8. Web Application

The project includes a Flask-based web application.

### Features

- Accepts six automobile specifications.
- Validates user inputs.
- Displays the predicted fuel efficiency category.
- Displays submitted measurements.
- Shows selected model information.
- Displays held-out test performance.
- Provides an explanation of model limitations.

## 9. Project Structure

```text
AI_Lab_13_Car_Prediction/
│
├── data/
│   └── auto_mpg.csv
│
├── model/
│   └── model.joblib
│
├── templates/
│   └── index.html
│
├── app.py
├── train_model.py
├── download_dataset.py
├── requirements.txt
└── README.md
```

## 10. Installation and Execution

### Requirements

- Python 3.11
- Flask
- Pandas
- NumPy
- Scikit-learn 1.6.1
- Joblib
- UCI ML Repository package

### Step 1: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 2: Download Dataset

Run the dataset download script:

```bash
python download_dataset.py
```

The dataset should be available at:

```text
data/auto_mpg.csv
```

### Step 3: Train the Model

```bash
python train_model.py
```

The trained model is saved at:

```text
model/model.joblib
```

### Step 4: Start Flask Application

```bash
python app.py
```

### Step 5: Open Website

Visit:

http://127.0.0.1:5000/

## 11. Project Limitation

Predictions are based on historical Auto MPG dataset patterns. Actual fuel efficiency may vary due to road conditions, driving habits, vehicle maintenance and environmental factors.

## 12. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Flask
- HTML
- CSS
- Google Colab
- Visual Studio Code

## 13. Conclusion

The project demonstrates how supervised machine learning can classify automobile fuel efficiency using numerical vehicle specifications.

Two classification algorithms were compared, and Decision Tree achieved better validation performance. The selected model was integrated into a Flask web application for interactive predictions.


## 14. Application Screenshots

### Homepage
![Homepage](screenshots/homepage.png)

### Successful Prediction
![Prediction Result](screenshots/prediction.png)

### Input Validation
![Input Validation](screenshots/validation.png)