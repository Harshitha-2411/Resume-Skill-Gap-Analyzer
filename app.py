import streamlit as st
import PyPDF2
from skills_database import skills_list
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-MiniLM-L6-v2')


def read_pdf(file):

    pdf_reader = PyPDF2.PdfReader(file)

    text = ""

    for page in pdf_reader.pages:
        text += page.extract_text()

    return text


def extract_skills(text):

    text = text.lower()

    found_skills = []

    for skill in skills_list:
        if skill in text:
            found_skills.append(skill)

    return list(set(found_skills))


def semantic_skill_gap(resume_skills, job_skills):

    missing = []

    for job_skill in job_skills:

        job_embedding = model.encode(job_skill, convert_to_tensor=True)

        found = False

        for res_skill in resume_skills:

            res_embedding = model.encode(res_skill, convert_to_tensor=True)

            similarity = util.pytorch_cos_sim(job_embedding, res_embedding)

            if similarity > 0.6:
                found = True
                break

        if not found:
            missing.append(job_skill)

    return missing


def calculate_match_score(resume_skills, job_skills):

    matched = 0

    for skill in job_skills:
        if skill in resume_skills:
            matched += 1

    score = (matched / len(job_skills)) * 100

    return round(score,2)


def generate_resume_feedback(score, missing_skills):

    feedback = []

    if score > 80:
        feedback.append("Your resume is highly aligned with the job.")

    elif score > 60:
        feedback.append("Your resume is moderately aligned. Improve missing skills.")

    else:
        feedback.append("Your resume needs improvement for this job role.")

    if len(missing_skills) > 0:
        feedback.append("Consider learning the missing skills listed below.")

    if score < 50:
        feedback.append("Add more relevant projects and technical experience.")

    return feedback


skill_resources = {

"python":"Learn Python from freeCodeCamp",
"machine learning":"Take Andrew Ng ML course",
"sql":"Practice SQL on LeetCode or HackerRank",
"tensorflow":"Follow TensorFlow tutorials",
"docker":"Learn Docker basics from Docker docs",
"aws":"Start AWS Cloud Practitioner course"

}


st.title("AI Resume Skill Gap Analyzer")

st.write("Upload your resume and compare it with a job description.")


uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

job_text = st.text_area("Paste Job Description")


if st.button("Analyze Resume"):

    with st.spinner("Analyzing Resume..."):

        resume_text = read_pdf(uploaded_file)

        resume_skills = extract_skills(resume_text)

        job_skills = extract_skills(job_text)

        missing_skills = semantic_skill_gap(resume_skills, job_skills)

        score = calculate_match_score(resume_skills, job_skills)

        feedback = generate_resume_feedback(score, missing_skills)


    st.subheader("Resume Match Score")

    st.write(f"{score}% Match with Job Description")

    st.progress(int(score))


    st.subheader("Skills Found in Resume")
    st.write(resume_skills)

    st.subheader("Skills Required for Job")
    st.write(job_skills)


    st.subheader("Missing Skills")
    st.write(missing_skills)


    if missing_skills:

        st.subheader("Recommended Skills to Learn")

        for skill in missing_skills:

            st.write("Skill:", skill)

            if skill in skill_resources:
                st.write("Resource:", skill_resources[skill])

            st.write("---")


    st.subheader("AI Resume Feedback")

    for f in feedback:
        st.write("-", f)