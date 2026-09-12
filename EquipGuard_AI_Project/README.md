# EquipGuard AI

EquipGuard AI is a machine learning based predictive maintenance system for industrial equipment. The system uses sensor data to estimate the possibility of machine failure and provides the current machine health, risk level, and maintenance suggestions.

## Project Objective

The main objective of this project is to identify possible machine failures before they happen. This can help reduce unexpected downtime and support preventive maintenance.

## Features

* Machine failure prediction using Random Forest
* Manual sensor data input
* Sensor data simulation
* Machine health score
* Failure probability
* Low, Medium, and High risk classification
* Maintenance recommendations
* Automatic machine monitoring
* Prediction history using SQLite
* Model evaluation results
* Feature importance visualization
* Streamlit web interface

## Input Parameters

The model uses five machine parameters:

* Air temperature [K]
* Process temperature [K]
* Rotational speed [rpm]
* Torque [Nm]
* Tool wear [min]

## Machine Learning Model

The project uses a Random Forest Classifier with balanced class weights.

The model was trained using the AI4I 2020 predictive maintenance dataset.

The trained model and decision threshold are stored in the `models` folder.

## Project Structure

```text
EquipGuard_AI_Project/
│
├── app.py
├── train_model.py
├── database.py
├── sensor_simulator.py
├── requirements.txt
│
├── data/
│   └── ai4i2020.csv
│
└── models/
    ├── predictive_maintenance_model.pkl
    ├── final_threshold.pkl
    └── metrics.json
```

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib
* Streamlit
* SQLite

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/SharmaNeha19/EquipGuard_AI_Project.git
```

### 2. Open the project folder

```bash
cd EquipGuard_AI_Project
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in the browser.

## Risk Levels

The system uses the following risk ranges:

| Risk Level | Failure Probability |
| ---------- | ------------------- |
| LOW        | Below 30%           |
| MEDIUM     | 30% to below 45%    |
| HIGH       | 45% or above        |

The decision threshold used by the project is 45%.

## Model Performance

The trained model achieved the following results during evaluation:

* Accuracy: 98.15%
* Precision: 73.13%
* Recall: 72.06%
* F1 Score: 72.59%
* ROC-AUC: 96.78%
* PR-AUC: 77.18%

## Maintenance Recommendations

The application provides recommendations based on machine conditions such as:

* High tool wear
* High torque
* High rotational speed
* High process temperature
* High air temperature
* Overall machine failure probability

## Database

Prediction results are stored locally using SQLite. The database is created automatically when the application runs.

The local database file is not required to be uploaded to GitHub.

## Project Purpose

This project was developed as an internship project to demonstrate the use of machine learning, sensor data, predictive maintenance, and a web-based monitoring dashboard for industrial equipment.

## Future Improvements

Some possible improvements include:

* Connecting the application to real industrial sensors
* Adding email or mobile alerts
* Using a cloud database for permanent prediction history
* Adding more machine parameters
* Trying additional machine learning models
* Deploying the system for continuous monitoring

## Author

Developed as an internship project using Python and machine learning.
