from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import streamlit as st
from src.resume_parser import parse_resume
from src.skill_extractor import extract_skills, categorize_skills
from src.experience_extractor import extract_skill_experience
from src.predict import predict
from src.train_model import ROLES

def upload_resume():
    up=st.file_uploader("Upload a PDF or DOCX resume",type=["pdf","docx"])
    if up:
        try:
            parsed=parse_resume(up); st.session_state["resume_text"]=parsed["text"]; st.session_state["parsed"]=parsed
            return parsed
        except Exception as e: st.error(str(e))
    return st.session_state.get("parsed")

def role_form():
    role=st.selectbox("Job role",list(ROLES))
    custom=st.text_area("Optional custom job description",height=110)
    desc=custom.strip() or f"Seeking {role} with skills {', '.join(ROLES[role])}"
    return role,desc,list(ROLES[role])

def show_resume(parsed, role, desc, required):
    text=parsed["text"]; skills=extract_skills(text); cats=categorize_skills(skills)
    st.subheader("Extracted resume details")
    st.write({"Email":parsed["email"],"Phone":parsed["phone"]})
    st.markdown("**Detected skills**: " + (", ".join(skills) if skills else "None detected"))
    st.json(cats)
    st.markdown("**Work experience section**"); st.write(parsed["experience_text"] or "Not found")
    st.markdown("**Skill-wise experience evidence**"); st.dataframe(extract_skill_experience(text),use_container_width=True)
    have={x.casefold() for x in skills}; st.write("Matching skills:", [x for x in required if x.casefold() in have]); st.write("Missing skills:",[x for x in required if x.casefold() not in have])
    st.session_state.update(resume_text=text,job_description=desc,required_skills=required,selected_role=role)

def prediction_panel():
    if not st.session_state.get("resume_text"): st.info("Analyze a resume first on the Resume Analysis page."); return
    try:
        r=predict(st.session_state["resume_text"],st.session_state["job_description"],st.session_state["required_skills"],minimum_experience=2,preferred_experience=4)
        a,b,c=st.columns(3); a.metric("ML predicted class",r["predicted_class"]); b.metric("Separate matching score",f"{r['matching_score']} / 100"); c.metric("Skill match",f"{r['features']['Skill_Match_Percentage']:.1f}%")
        st.caption("Class probabilities describe this model's output distribution; they are not hiring probabilities.")
        if r["class_probabilities"]: st.bar_chart(r["class_probabilities"])
        st.metric("Text similarity",f"{r['features']['Text_Similarity_Score']:.3f}"); st.metric("Experience match",f"{r['features']['Experience_Match_Score']:.1f}%")
        st.write("Missing skills:",r["missing_skills"]); st.write("Experience gaps:",r["experience_gaps"] or "No minimum gap indicated"); st.write("Recommended skills:",r["recommended_skills"])
    except FileNotFoundError as e: st.error(str(e))
