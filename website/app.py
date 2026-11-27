from pathlib import Path
import sys
import streamlit as st
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from components import upload_resume, role_form, show_resume, prediction_panel
st.set_page_config(page_title="HireSense AI",page_icon="🎯",layout="wide")
st.markdown("<style>.stApp{background:#f5f8fc}.block-container{padding-top:1.8rem}h1,h2{color:#102a56}</style>",unsafe_allow_html=True)
st.sidebar.title("🎯 HireSense AI")
page=st.sidebar.radio("Navigate",["Home","Resume Analysis","ML Prediction","Model Performance","Candidate Comparison"])
st.sidebar.caption("Decision support prototype · synthetic training data")
if page=="Home":
    st.title("HireSense AI"); st.subheader("Resume–job matching with transparent ML decision support")
    st.write("A local academic prototype that parses resumes, extracts skills, computes role-specific match features, and compares five classifiers trained on simulated candidate-job examples.")
    st.header("Problem and objective"); st.write("Manual resume screening is time-consuming and inconsistent. This project demonstrates a reproducible workflow for organizing resume evidence and comparing it against a job profile. It does not make hiring decisions.")
    st.header("How it works"); st.write("Resume parsing → skill and evidence extraction → matching features → trained classifier → recruiter review")
    st.header("Features"); st.write("PDF/DOCX parsing · skill categorization · skill experience evidence · role matching · model comparison · candidate ranking")
    st.header("Technology"); st.write("Python · pandas · scikit-learn · TF-IDF · Streamlit · Plotly · pypdf · python-docx · joblib")
elif page=="Resume Analysis":
    st.title("Resume Analysis"); parsed=upload_resume(); role,desc,required=role_form()
    if parsed: show_resume(parsed,role,desc,required)
elif page=="ML Prediction":
    st.title("Suitability Prediction"); prediction_panel()
elif page=="Model Performance":
    st.title("Model Performance")
    from src.evaluation import load_metrics,load_comparison
    metrics=load_metrics(); comparison=load_comparison()
    if metrics is None or comparison is None: st.warning("Evaluation files are missing. Run `python -m src.train_model` from the project root.")
    else:
        st.caption(metrics["synthetic_data_notice"]); st.write("Selected model:",metrics["best_model"]); st.dataframe(comparison,use_container_width=True)
        st.bar_chart(comparison.set_index("Model")[["Accuracy","Macro_F1","Weighted_F1"]])
        st.subheader("Training versus test Macro-F1"); st.bar_chart(comparison.set_index("Model")[["Train_Macro_F1","Macro_F1"]])
        st.subheader("Test confusion matrix"); st.dataframe(metrics["confusion_matrix"],use_container_width=True)
        st.subheader("Classification report"); st.json(metrics["classification_report"])
        st.subheader("Synthetic label distribution"); st.bar_chart(metrics["class_distribution"])
elif page=="Candidate Comparison":
    st.title("Candidate Comparison")
    import pandas as pd
    from src.predict import predict
    from src.train_model import ROLES
    csv=ROOT/'data'/'candidates.csv'
    if not csv.exists(): st.warning("Synthetic candidate data is missing. Run training first.")
    else:
        candidates=pd.read_csv(csv); role=st.selectbox("Compare for role",list(ROLES)); selected=st.multiselect("Select candidates",candidates.Candidate_ID.tolist(),default=candidates.Candidate_ID.head(5).tolist())
        rows=[]; req=list(ROLES[role]); desc=f"Seeking {role} with skills {', '.join(req)}"
        for _,c in candidates[candidates.Candidate_ID.isin(selected)].iterrows():
            r=predict(c.Resume_Text,desc,req,2,4,int(c.Total_Experience_Months))
            rows.append({"Candidate_ID":c.Candidate_ID,"Predicted_Class":r["predicted_class"],"Matching_Score":r["matching_score"],"Skill_Match_%":r["features"]["Skill_Match_Percentage"],"Relevant_Experience_Months":c.Total_Experience_Months,"Missing_Skills":", ".join(r["missing_skills"])})
        if rows:
            df=pd.DataFrame(rows).sort_values("Matching_Score",ascending=False); st.dataframe(df,use_container_width=True); st.bar_chart(df.set_index("Candidate_ID")["Matching_Score"])
