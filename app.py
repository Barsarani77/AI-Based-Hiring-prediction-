from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os

# -----------------------
# 1. Load Model Safely
# -----------------------
# This expects 'hiring_prediction_model.pkl' to be in the same folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hiring_prediction_model.pkl")

# Load the full pipeline (preprocessor + model)
model = joblib.load(MODEL_PATH)

# -----------------------
# 2. FastAPI App Setup
# -----------------------
app = FastAPI(
    title="AI Hiring Prediction API",
    description="Predicts if a candidate should be hired based on resume data.",
    version="1.0"
)

# -----------------------
# 3. Input Schema
# -----------------------
# Matches the columns from the hiring dataset 
class CandidateInput(BaseModel):
    Skills: str  # Comma-separated string (e.g., "Python, SQL")
    Experience_Years: int
    Education: str
    Certifications: str
    Job_Role: str
    Salary_Expectation: float
    Projects_Count: int
    AI_Score: float

# -----------------------
# 4. Endpoints
# -----------------------
@app.get("/")
def home():
    return {"message": "AI Hiring System API is online"}

@app.post("/predict")
def predict(data: CandidateInput):
    # Calculate Skills_Count (feature engineering used during training)
    skills_list = data.Skills.split(',')
    skills_count = len([s for s in skills_list if s.strip()])

    # Create DataFrame for the model
    # Note: Column names must match the Training Data exactly (minus Name/ResumeID)
    input_df = pd.DataFrame([{
        "Experience (Years)": data.Experience_Years,
        "Education": data.Education,
        "Certifications": data.Certifications,
        "Job Role": data.Job_Role,
        "Salary Expectation ($)": data.Salary_Expectation,
        "Projects Count": data.Projects_Count,
        "AI Score (0-100)": data.AI_Score,
        "Skills_Count": skills_count
    }])

    # Get Prediction
    prediction = model.predict(input_df)[0]
    
    # Map numeric result back to label
    result = "Hire" if prediction == 1 else "Reject"

    return {
        "recruiter_decision": result,
        "probability_score": float(model.predict_proba(input_df)[0][prediction])
    }

# To run this: uvicorn app:app --reload