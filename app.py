import os
import streamlit as st
import pandas as pd
import numpy as np
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from scipy.sparse import hstack

# -------------------------------
# LOAD DATA
# -------------------------------
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, "AI-Based Hiring Prediction System.csv")
df = pd.read_csv(csv_path)

# Clean target
df['Recruiter Decision'] = df['Recruiter Decision'].str.strip().str.lower()
df['Recruiter Decision'] = df['Recruiter Decision'].map({'hire':1, 'reject':0})

# Fill missing text
df['Skills'] = df['Skills'].fillna('')
df['Certifications'] = df['Certifications'].fillna('')
df['Job Role'] = df['Job Role'].fillna('')

# Combine text
df['combined_text'] = df['Skills'] + ' ' + df['Certifications'] + ' ' + df['Job Role']

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text

df['combined_text'] = df['combined_text'].apply(clean_text)

# TF-IDF
tfidf = TfidfVectorizer(max_features=500)
X_text = tfidf.fit_transform(df['combined_text'])

# Encode education
le = LabelEncoder()
df['Education'] = le.fit_transform(df['Education'])

# Structured data
X_structured = df[['Experience (Years)', 'Education', 'Salary Expectation ($)', 'Projects Count']]

# Scale
scaler = StandardScaler()
X_structured_scaled = scaler.fit_transform(X_structured)

# Combine
X = hstack([X_text, X_structured_scaled])
y = df['Recruiter Decision']

# Train model
model = LogisticRegression()
model.fit(X, y)

# -------------------------------
# PREDICTION FUNCTION
# -------------------------------
def predict_hiring(skills, experience, education, certifications, projects, salary):
    
    text = skills + ' ' + certifications
    text = clean_text(text)
    text_vec = tfidf.transform([text])
    
    edu = le.transform([education])[0]
    structured = [[experience, edu, salary, projects]]
    structured_scaled = scaler.transform(structured)
    
    final_input = hstack([text_vec, structured_scaled])
    
    pred = model.predict(final_input)[0]
    prob = model.predict_proba(final_input)[0][1]
    
    return pred, prob

# -------------------------------
# STREAMLIT UI
# -------------------------------
st.title("🤖 AI Hiring Prediction System")

skills = st.text_input("Skills")
experience = st.number_input("Experience", min_value=0)
education = st.selectbox("Education", le.classes_)
certifications = st.text_input("Certifications")
projects = st.number_input("Projects", min_value=0)
salary = st.number_input("Salary", min_value=0)

if st.button("Predict"):
    pred, prob = predict_hiring(
        skills, experience, education, certifications, projects, salary
    )
    
    if pred == 1:
        st.success(f"✅ Hired (Confidence: {prob:.2f})")
    else:
        st.error(f"❌ Rejected (Confidence: {prob:.2f})")