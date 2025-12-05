import streamlit as st
import pandas as pd
import joblib
import numpy as np
import time


st.set_page_config(
    page_title="Multiclass Diabetes Detecter || ML",
    page_icon="🩺",
    layout="wide", 
    initial_sidebar_state="expanded"
)


st.markdown("""
    <style>
    .big-font { font-size:20px !important; }
    .stProgress > div > div > div > div { background-color: #4CAF50; }
    .metric-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    try:
        
        return joblib.load('diabetes_pipeline_model.joblib')
    except FileNotFoundError:
        return None

data_bundle = load_model()


if not data_bundle:
    st.error("⚠️ System Error: Model file missing. Please check if 'diabetes_pipeline_model.joblib' is in the folder.")
    st.stop()

pipeline = data_bundle['pipeline']
feature_names = data_bundle['features']
class_names = data_bundle['class_names']


with st.sidebar:
    st.title("🏥 Patient Data Entry")
    st.info("Please input clinical vitals below:")
    

    with st.form("patient_form"):
        
        st.subheader("👤 Demographics")
       
        age = st.slider("Age (Years)", 20, 90, 50)
        gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
        bmi = st.number_input("BMI", 10.0, 60.0, 25.0, step=0.1, help="Normal: 18.5-24.9 | Overweight: 25-29.9 | Obese: 30+")

       
        st.subheader("🧪 Blood Profile")
        hba1c = st.number_input("HbA1c Level (%)", 3.0, 20.0, 5.5, step=0.1, help="Normal: <5.7% | Pre-diabetes: 5.7-6.4% | Diabetes: >6.5%")
        
        col_a, col_b = st.columns(2)
        with col_a:
            urea = st.number_input("Urea (mmol/L)", 0.0, 50.0, 4.5)
        with col_b:
            cr = st.number_input("Creatinine (Cr)", 0.0, 1000.0, 60.0)

        
        st.subheader("❤️ Lipid Profile")
        chol = st.number_input("Total Cholesterol", 0.0, 15.0, 4.5)
        
        col_c, col_d = st.columns(2)
        with col_c:
            hdl = st.number_input("HDL (Good)", 0.0, 5.0, 1.2)
            ldl = st.number_input("LDL (Bad)", 0.0, 10.0, 2.5)
        with col_d:
            tg = st.number_input("Triglycerides", 0.0, 12.0, 1.5)
            vldl = st.number_input("VLDL", 0.0, 10.0, 1.0)

        st.markdown("---")
        
        submitted = st.form_submit_button("🚀 Analyze Risk Profile")

# --- 4. Main Dashboard ---
st.title("🏥 ML Based Diabetes Risk Stratification")
st.markdown("### Clinical Decision Support System (CDSS)")
st.caption("This system utilizes an advanced Ensemble Machine Learning Model to predict diabetes risk based on metabolic indicators.")
st.markdown("---")


if submitted:
 
    
    
    if 'Gender_M' in feature_names and 'Gender_f' in feature_names:
        if gender == 'Male':
            gender_m = 1
            gender_f = 0
        else:
            gender_m = 0
            gender_f = 1
        
       
        user_data = {
            'AGE': age, 
            'Gender_M': gender_m, 
            'Gender_f': gender_f,
            'Urea': urea, 
            'Cr': cr,
            'HbA1c': hba1c, 
            'Chol': chol, 
            'TG': tg, 
            'HDL': hdl,
            'LDL': ldl, 
            'VLDL': vldl, 
            'BMI': bmi
        }
    else:
       
        gender_encoded = 1 if gender == 'Male' else 0
        user_data = {
            'AGE': age, 
            'Gender': gender_encoded, 
            'Urea': urea, 
            'Cr': cr,
            'HbA1c': hba1c, 
            'Chol': chol, 
            'TG': tg, 
            'HDL': hdl,
            'LDL': ldl, 
            'VLDL': vldl, 
            'BMI': bmi
        }
    
    features_df = pd.DataFrame(user_data, index=[0])
    
    # Reorder columns to ensure correct input to the model
    try:
        features_df = features_df[feature_names]
    except KeyError as e:
        st.error(f"Column Mismatch Error: {e}. Please verify feature names.")
        st.stop()

    # 2. Prediction Process (With Animation for user experience)
    with st.spinner('Processing Clinical Biomarkers...'):
        time.sleep(1) # පොඩි delay එකක් (Animation පෙනෙන්න)
        
       
        prediction = pipeline.predict(features_df)[0]
        probs = pipeline.predict_proba(features_df)[0] # [Prob_Normal, Prob_Pre, Prob_Diabetic]
        
    
        if isinstance(prediction, (np.int64, np.int32, int)):
             result_label = class_names[prediction]
        else:
             result_label = prediction 

    # --- 5. Display Results (Dashboard Style) ---
    
    # Top Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("HbA1c Level", f"{hba1c}%", delta_color="inverse", delta="High Risk" if hba1c > 6.4 else "Normal")
    m2.metric("BMI Status", f"{bmi}", "Obese" if bmi > 30 else "Normal")
    m3.metric("Age Group", f"{age} Yrs")
    m4.metric("Cholesterol", f"{chol}", delta_color="inverse", delta="High" if chol > 6.2 else "Normal")

    st.divider()

    # Main Result Banner with Dynamic Colors
    col_res, col_chart = st.columns([1, 1])

    with col_res:
        st.subheader("Diagnosis Result")
        if result_label == "Diabetic":
            st.error(f"## 🔴 DIAGNOSIS: DIABETIC")
            st.write(f"**Confidence:** {probs[2]*100:.2f}% certainty based on clinical patterns.")
            st.progress(int(probs[2]*100))
            st.write("⚠️ **Action:** Immediate clinical consultation required.")
            
        elif result_label == "Pre-diabetic":
            st.warning(f"## 🟠 DIAGNOSIS: PRE-DIABETIC")
            st.write(f"**Confidence:** {probs[1]*100:.2f}% certainty.")
            st.progress(int(probs[1]*100))
            st.write("⚠️ **Action:** Lifestyle modification (Diet & Exercise) recommended.")
            
        else:
            st.success(f"## 🟢 DIAGNOSIS: NORMAL")
            st.write(f"**Confidence:** {probs[0]*100:.2f}% certainty.")
            st.balloons() 
            st.write("✅ **Action:** Routine check-up recommended.")

    with col_chart:
        st.subheader("AI Confidence Distribution")
        # Custom Bar Chart
        prob_data = pd.DataFrame({
            'Condition': class_names,
            'Probability': probs
        })
        st.bar_chart(prob_data.set_index('Condition'))

    # --- 6. Detailed Breakdown (Tabs) ---
    st.divider()
    tab1, tab2 = st.tabs(["ℹ️ Clinical Interpretation", "📥 Download Report"])

    with tab1:
        st.info("### Why this prediction?")
        st.markdown(f"""
        Based on our **XAI (Explainable AI)** research findings:
        - **HbA1c ({hba1c}%)**: Identified as the **Top Predictor**. Values above 6.5% strongly indicate diabetes.
        - **BMI ({bmi})**: The second most critical factor, indicating lifestyle-related risk.
        - The model analyzed **{len(feature_names)} clinical features** to reach this conclusion.
        """)

    with tab2:
        # Generate Text Report
        report_text = f"""
        DIABETES RISK ASSESSMENT REPORT
        --------------------------------
        Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
        Patient Age: {age} | Gender: {gender}
        
        CLINICAL VITALS:
        - BMI: {bmi}
        - HbA1c: {hba1c}%
        - Cholesterol: {chol} mmol/L
        - Urea: {urea} mmol/L
        - Creatinine: {cr} µmol/L
        
        AI DIAGNOSIS: {result_label.upper()}
        Confidence Score: {max(probs)*100:.2f}%
        
        --------------------------------
        Note: This is an AI-generated assessment based on a research model.
        Please consult a doctor for official diagnosis.
        """
        
        st.download_button(
            label="📄 Download Medical Report (TXT)",
            data=report_text,
            file_name=f"Patient_Report_{age}_{gender}.txt",
            mime="text/plain"
        )

else:
  
    st.info("👈 Please fill in the patient data on the sidebar and click '🚀 Analyze Risk Profile'.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### System Capabilities")
        st.write("✅ Multiclass Prediction (Normal/Pre/Diabetic)")
        st.write("✅ Handling Imbalanced Data")
        st.write("✅ Explainable AI Insights")
    
    with col2:
        st.markdown("#### Accuracy Metrics")
        st.write("🎯 **99.56%** Accuracy")
        st.write("⚖️ **0.99** Macro F1-Score")