import streamlit as st
import pandas as pd
import joblib
import os
import base64

# -----------------------
# Page Configuration
# -----------------------
st.set_page_config(
    page_title="AI hiring Prediction",
    page_icon="💼",
    layout="centered"
)

# -----------------------
# Load Background Image
# -----------------------
def get_base64_of_image(image_path):
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    return ""

# Note: Replace 'hiring_bg.jpg' with your actual image path or a URL
bg_image = get_base64_of_image("")

st.markdown(f"""
<style>
.stApp {{
    background: linear-gradient(rgba(10, 25, 47, 0.85), rgba(10, 25, 47, 0.85)),
    url("data:image/jpg;base64,{bg_image}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}}

.title {{
    text-align: center;
    color: #64ffda;
    font-size: 40px;
    font-weight: bold;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}}

.subtitle {{
    text-align: center;
    color: #ccd6f6;
    margin-bottom: 30px;
    font-size: 18px;
}}

label {{
    color: #e6f1ff !important;
    font-weight: 500;
}}

.result-hire {{
    background: rgba(46, 204, 113, 0.9);
    color: white;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    border: 2px solid #27ae60;
}}

.result-reject {{
    background: rgba(231, 76, 60, 0.9);
    color: white;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    border: 2px solid #c0392b;
}}

div[data-baseweb="select"] > div {{
    background-color: #112240 !important;
    color: white !important;
}}
</style>
""", unsafe_allow_html=True)

# -----------------------
# App Header
# -----------------------
st.markdown("""
<div class="title">💼 AI Hiring Prediction System</div>
<div class="subtitle">
Analyze candidate potential using Machine Learning
</div>
""", unsafe_allow_html=True)

st.divider()

# -----------------------
# Load Model
# -----------------------
@st.cache_resource
def load_model():
    return joblib.load("hiring_prediction_model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Model file not found. Please run the training script first.")
    st.stop()

# -----------------------
# Input Fields (UI)
# -----------------------
col1, col2 = st.columns(2)

with col1:
    job_role = st.selectbox("Job Role", 
                            ["Software Engineer", "Data Scientist", "AI Researcher", "Cybersecurity Analyst"])
    education = st.selectbox("Education Level", 
    ["B.Sc", "B.Tech", "M.Tech", "MBA", "PhD"])
    experience = st.number_input("Experience (Years)", 0, 40, step=1)
    projects = st.number_input("Projects Count", 0, 50, step=1)

with col2:
    certifications = st.selectbox("Certifications", 
    ["None", "AWS Certified", "Google ML", "Deep Learning Specialization"])
    ai_score = st.slider("AI Assessment Score", 0, 100, 75)
    salary = st.number_input("Salary Expectation ($)", 30000, 200000, step=5000)
    skills = st.text_area("Skills (Comma separated)", "Python, SQL, React")

# -----------------------
# Prediction Logic
# -----------------------
if st.button("🚀 Evaluate Candidate"):
    # Pre-process inputs
    skills_list = [s.strip() for s in skills.split(",") if s.strip()]
    skills_count = len(skills_list)
    
    # Create DataFrame to match training format
    input_df = pd.DataFrame([{
        "Experience (Years)": experience,
        "Education": education,
        "Certifications": certifications,
        "Job Role": job_role,
        "Salary Expectation ($)": salary,
        "Projects Count": projects,
        "AI Score (0-100)": ai_score,
        "Skills_Count": skills_count
    }])

    # Predict
    prediction = model.predict(input_df)[0]
    # Predict Probability for better feedback
    probability = model.predict_proba(input_df)[0][1] 

    st.markdown("---")
    
    if prediction == 1:
        st.markdown(f"""
        <div class='result-hire'>
            ✅ RECOMMENDED FOR HIRE<br>
            <span style='font-size: 16px; font-weight: normal;'>
                Confidence Score: {probability*100:.1f}%
            </span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class='result-reject'>
            ❌ NOT RECOMMENDED<br>
            <span style='font-size: 16px; font-weight: normal;'>
                Confidence Score: {(1-probability)*100:.1f}%
            </span>
        </div>
        """, unsafe_allow_html=True)

    # Show Feature breakdown for transparency
    with st.expander("See Candidate Profile Summary"):
        st.write(f"**Total Skills Identified:** {skills_count}")
        st.write(f"**Calculated Score:** {ai_score}/100")