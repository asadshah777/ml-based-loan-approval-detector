from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

# Allow Next.js frontend to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to the frontend URL
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model and encoders
model = joblib.load('loan_model.pkl')
encoders = joblib.load('encoders.pkl')

class LoanInput(BaseModel):
    Gender: str
    Married: str
    Dependents: float
    Education: str
    Self_Employed: str
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float
    Credit_History: float
    Property_Area: str

@app.post("/predict")
def predict_loan(data: LoanInput):
    # Convert input to a DataFrame
    input_data = pd.DataFrame([data.dict()])
    
    # Encode categorical features just like during training
    for col in input_data.columns:
        if col in encoders:
            input_data[col] = encoders[col].transform(input_data[col])
            
    # Make Prediction
    prediction = model.predict(input_data)
    
    # Decode Prediction back to 'Y' or 'N'
    final_status = encoders['Loan_Status'].inverse_transform(prediction)
    
    return {"approval_status": final_status[0]}
