# Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("LoanApprovalPrediction.csv")

# Remove Loan_ID if present
if 'Loan_ID' in df.columns:
    df.drop('Loan_ID', axis=1, inplace=True)

# Fill missing values
for col in df.columns:
    if pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].mean())
    else:
        df[col] = df[col].fillna(df[col].mode()[0])

# Convert categorical columns to numeric
encoders = {}
for col in df.columns:
    if not pd.api.types.is_numeric_dtype(df[col]):
        encoders[col] = LabelEncoder()
        df[col] = encoders[col].fit_transform(df[col])

# Features and Target
X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", round(accuracy * 100, 2), "%")

# --- Predicting on Custom Data ---
print("\n--- Custom Prediction ---")
custom_input = pd.DataFrame([{
    'Gender': 'Male', 
    'Married': 'Yes', 
    'Dependents': 1.0, 
    'Education': 'Graduate', 
    'Self_Employed': 'No', 
    'ApplicantIncome': 5000, 
    'CoapplicantIncome': 2000.0, 
    'LoanAmount': 150.0, 
    'Loan_Amount_Term': 360.0, 
    'Credit_History': 0.0,  # Changed from 1.0 to 0.0
    'Property_Area': 'Urban'
}])

# Encode the categorical data in the custom input using our saved encoders
for col in custom_input.columns:
    if col in encoders:
        custom_input[col] = encoders[col].transform(custom_input[col])

# Predict
custom_pred = model.predict(custom_input)

# Decode target back to 'Y' or 'N'
final_status = encoders['Loan_Status'].inverse_transform(custom_pred)
print(f"Loan Approval Status for custom input: {final_status[0]}")

# --- Save the Model and Encoders ---
import joblib
joblib.dump(model, 'loan_model.pkl')
joblib.dump(encoders, 'encoders.pkl')
print("\nModel and encoders saved successfully!")