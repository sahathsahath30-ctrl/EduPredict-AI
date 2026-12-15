import pandas as pd
import joblib
from pathlib import Path
from functools import lru_cache

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "student_model.pkl"


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL_PATH)


def predict_student(study_hours, attendance, gpa):

    bundle = load_model()
    model = bundle["model"]

    student_data = pd.DataFrame({
        "study_hours": [study_hours],
        "attendance_pct": [attendance],
        "previous_gpa": [gpa]
    })

    prediction = int(model.predict(student_data)[0])

    return "Pass" if prediction == 0 else "Fail"


def predict_details(study_hours, attendance, gpa):

    if not 0 <= study_hours <= 24:
        raise ValueError("Study hours must be between 0 and 24.")

    if not 0 <= attendance <= 100:
        raise ValueError("Attendance must be between 0 and 100.")

    if not 0 <= gpa <= 4:
        raise ValueError("GPA must be between 0 and 4.")

    bundle = load_model()
    model = bundle["model"]

    student_data = pd.DataFrame({
        "study_hours": [study_hours],
        "attendance_pct": [attendance],
        "previous_gpa": [gpa]
    })

    prediction = int(model.predict(student_data)[0])

    probabilities = model.predict_proba(student_data)[0]

    classes = list(model.classes_)

    fail_probability = float(
        probabilities[classes.index(1)]
    ) * 100

    pass_probability = float(
        probabilities[classes.index(0)]
    ) * 100

    result = "Pass" if prediction == 0 else "Fail"

    if fail_probability >= 60:
        risk = "High Risk"

    elif fail_probability >= 30:
        risk = "Medium Risk"

    else:
        risk = "Low Risk"

    recommendations = []

    if study_hours < 3:
        recommendations.append(
            "Develop a consistent daily study schedule."
        )

    if attendance < 75:
        recommendations.append(
            "Improve attendance and attend scheduled classes."
        )

    if gpa < 2.5:
        recommendations.append(
            "Seek academic guidance and additional learning support."
        )

    if risk == "High Risk":
        recommendations.append(
            "Arrange a meeting with an academic advisor."
        )

    if not recommendations:
        recommendations.append(
            "Maintain your current academic habits and review progress regularly."
        )

    return {
        "result": result,
        "pass_probability": pass_probability,
        "fail_probability": fail_probability,
        "risk": risk,
        "recommendations": recommendations,
        "model_name": bundle["model_name"]
    }