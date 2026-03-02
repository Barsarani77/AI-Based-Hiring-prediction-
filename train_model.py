import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------
# 1. Load Dataset
# -----------------------
# Ensure the CSV file is in the same directory
try:
    df = pd.read_csv("/content/AI-Based Hiring Prediction System.csv")
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'AI-Based Hiring Prediction System.csv' not found.")
    exit()

# -----------------------
# 2. Preprocessing & Feature Engineering
# -----------------------
# Fill missing values in Certifications with 'None'
df['Certifications'] = df['Certifications'].fillna('None')

# Feature Engineering: Count the number of skills listed
df['Skills_Count'] = df['Skills'].apply(lambda x: len(x.split(',')) if isinstance(x, str) else 0)

# Drop identifiers and the raw Skills column
X = df.drop(['Resume_ID', 'Name', 'Skills', 'Recruiter Decision'], axis=1)

# Encode target variable: Hire -> 1, Reject -> 0
y = df['Recruiter Decision'].map({'Hire': 1, 'Reject': 0})

# -----------------------
# 3. Define the Pipeline
# -----------------------
# Identify numeric and categorical columns
numeric_features = ['Experience (Years)', 'Salary Expectation ($)', 'Projects Count', 'AI Score (0-100)', 'Skills_Count']
categorical_features = ['Education', 'Certifications', 'Job Role']

# Create transformers
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine transformers into a preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# Define the final pipeline with a Random Forest model
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=200, 
        random_state=42, 
        class_weight='balanced'
    ))
])

# -----------------------
# 4. Train-Test Split
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)

# -----------------------
# 5. Model Training
# -----------------------
print("Training the model...")
pipeline.fit(X_train, y_train)

# -----------------------
# 6. Evaluation
# -----------------------
y_pred = pipeline.predict(X_test)

print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Reject', 'Hire']))

# -----------------------
# 7. Save Model & Artifacts
# -----------------------
model_filename = "hiring_prediction_model.pkl"
joblib.dump(pipeline, model_filename)
print(f"\nModel saved successfully as '{model_filename}'")

# Example: How to use the saved model for a new candidate
# new_candidate = pd.DataFrame([{
#     'Experience (Years)': 5,
#     'Education': 'B.Tech',
#     'Certifications': 'AWS Certified',
#     'Job Role': 'Software Engineer',
#     'Salary Expectation ($)': 80000,
#     'Projects Count': 4,
#     'AI Score (0-100)': 85,
#     'Skills_Count': 3
# }])
# prediction = pipeline.predict(new_candidate)
# print("Prediction for New Candidate:", "Hire" if prediction[0] == 1 else "Reject")