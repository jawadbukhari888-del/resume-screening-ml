import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Resume Matcher", layout="centered")

st.title("📄 AI Resume Screening System")

st.write("Match your resume with job description using AI")


resume = st.text_area("Paste Your Resume Here")
job_desc = st.text_area("Paste Job Description Here")

if st.button("Check Match"):

    if resume and job_desc:
        docs = [resume, job_desc]

        tfidf = TfidfVectorizer()
        matrix = tfidf.fit_transform(docs)

        similarity = cosine_similarity(matrix[0:1], matrix[1:2])
        score = round(similarity[0][0] * 100, 2)

        st.subheader(f"✅ Match Score: {score}%")

        if score < 50:
            st.error("❌ Low match! Add more relevant skills.")
        elif score < 75:
            st.warning("⚠️wrong match improve keywords.")
        else:
            st.success("🔥 Strong match! You're ready to apply.")

    else:
        st.warning("Please enter both fields.")