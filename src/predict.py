"""Model-backed predictions and separate deterministic matching score."""
from pathlib import Path
from joblib import load
from .feature_engineering import make_features, feature_frame
from .skill_extractor import extract_skills, compare_skills

ROOT=Path(__file__).resolve().parents[1]
def predict(resume_text, job_description, required_skills=None, minimum_experience=0, preferred_experience=None, relevant_experience_months=0, model_path=None):
    path=Path(model_path) if model_path else ROOT/'models'/'best_model.joblib'
    if not path.exists(): raise FileNotFoundError("Trained model not found. Run `python -m src.train_model` first.")
    required=required_skills or extract_skills(job_description)
    f=make_features(resume_text,job_description,required,minimum_experience,preferred_experience,relevant_experience_months)
    model=load(path); frame=feature_frame(f); label=model.predict(frame)[0]
    probabilities=dict(zip(model.classes_,map(float,model.predict_proba(frame)[0]))) if hasattr(model,"predict_proba") else {}
    matches,missing=compare_skills(extract_skills(resume_text),required)
    # Transparent rubric score is independent from model class/probability.
    score=.45*f['Skill_Match_Percentage']+.2*f['Text_Similarity_Score']*100+.25*f['Experience_Match_Score']+.1*f['Preferred_Experience_Score']
    return {"predicted_class":label,"matching_score":round(score,1),"class_probabilities":probabilities,"features":f,"matching_skills":matches,"missing_skills":missing,"experience_gaps":([f"Minimum: {minimum_experience} years; supplied relevant experience: {relevant_experience_months/12:.1f} years"] if relevant_experience_months/12<minimum_experience else []),"recommended_skills":missing}
