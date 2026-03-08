import streamlit as st
import pandas as pd
import joblib
import os
import base64

# -----------------------
# Page Config
# -----------------------
st.set_page_config(
    page_title="AI Hiring Prediction",
    page_icon="💼",
    layout="centered"
)

# -----------------------
# Background Image
# -----------------------
def get_base64_of_image(image_path):
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    return ""

bg_image = get_base64_of_image("ai-based-hiring-prediction.jpeg")

st.markdown(f"""
<style>
.stApp {{
    background: linear-gradient(rgba(10,25,47,0.85), rgba(10,25,47,0.85)),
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
}}

.subtitle {{
    text-align: center;
    color: #ccd6f6;
    margin-bottom: 30px;
}}

.result-box {{
    padding: 30px;
    border-radius: 15px;
    text-align: center;
    font-size: 26px;
    font-weight: bold;
}}
</style>
""", unsafe_allow_html=True)

# -----------------------
# Load Model
# -----------------------
@st.cache_resource
def load_model():
    return joblib.load("hiring_prediction_model.pkl")

model = load_model()

# -----------------------
# Session State Setup
# -----------------------
if "page" not in st.session_state:
    st.session_state.page = "home"

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "probability" not in st.session_state:
    st.session_state.probability = None


# ==========================
# 🏠 HOME PAGE (FORM)
# ==========================
if st.session_state.page == "home":

    st.markdown("""
    <div class="title">💼 AI Hiring Prediction System</div>
    <div class="subtitle">Analyze candidate potential using Machine Learning</div>
    """, unsafe_allow_html=True)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        job_role = st.selectbox(
            "Job Role",
            ["Software Engineer", "Data Scientist", "AI Researcher", "Cybersecurity Analyst"]
        )

        education = st.selectbox(
            "Education Level",
            ["B.Sc", "B.Tech", "M.Tech", "MBA", "PhD"]
        )

        experience = st.number_input("Experience (Years)", 0, 40, step=1)
        projects = st.number_input("Projects Count", 0, 50, step=1)

    with col2:
        certifications = st.selectbox(
            "Certifications",
            ["None", "AWS Certified", "Google ML", "Deep Learning Specialization"]
        )

        ai_score = st.slider("AI Assessment Score", 0, 100, 75)
        salary = st.number_input("Salary Expectation ($)", 30000, 200000, step=5000)
        skills = st.text_area("Skills (Comma separated)", "Python, SQL, React")

    if st.button("🚀 Predict Candidate"):

        skills_list = [s.strip() for s in skills.split(",") if s.strip()]
        skills_count = len(skills_list)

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

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        st.session_state.prediction = prediction
        st.session_state.probability = probability
        st.session_state.page = "result"

        st.rerun()


# ==========================
# 📊 RESULT PAGE
# ==========================
elif st.session_state.page == "result":

    st.markdown("""
    <div class="title">📊 Prediction Result</div>
    """, unsafe_allow_html=True)

    st.divider()

    prediction = st.session_state.prediction
    probability = st.session_state.probability

    if prediction == 1:
        st.markdown(f"""
        <div class="result-box" style="background:rgba(46,204,113,0.9); color:white;">
        ✅ RECOMMENDED FOR HIRE <br><br>
        Confidence: {probability*100:.1f}%
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-box" style="background:rgba(231,76,60,0.9); color:white;">
        ❌ NOT RECOMMENDED <br><br>
        Confidence: {(1-probability)*100:.1f}%
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🔁 Predict Again"):
            st.session_state.page = "home"
            st.rerun()

    with col2:
        if st.button("🏠 Go Home"):
            st.session_state.page = "home"
            st.rerun()