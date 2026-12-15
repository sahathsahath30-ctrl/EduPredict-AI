import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from model_utils import predict_details, load_model


# =============================================
# PAGE CONFIGURATION
# =============================================

st.set_page_config(
    page_title="EduPredict AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent


# =============================================
# PROFESSIONAL CSS DESIGN
# =============================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #07111F,
        #0F172A,
        #172554
    );
    color: #FFFFFF;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #0F172A,
        #172554,
        #312E81
    );
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

.hero {
    background: linear-gradient(
        120deg,
        #2563EB,
        #7C3AED,
        #0891B2
    );
    padding: 42px;
    border-radius: 24px;
    margin-bottom: 28px;
    box-shadow: 0 15px 40px #00000035;
    animation: appear 0.8s ease-in-out;
}

.hero h1 {
    font-size: 43px;
    margin: 0;
    color: white !important;
}

.hero p {
    font-size: 17px;
    color: #E0E7FF;
    margin-top: 14px;
}

.brand {
    text-align: center;
    padding: 20px 8px;
    border-radius: 18px;
    background: linear-gradient(
        135deg,
        #2563EB,
        #7C3AED
    );
    margin-bottom: 25px;
}

.brand h2 {
    margin: 0;
    color: white !important;
}

.brand p {
    font-size: 12px;
    color: #E0E7FF;
}

.metric-card {
    padding: 24px;
    border-radius: 20px;
    color: white;
    min-height: 145px;
    box-shadow: 0 10px 25px #00000030;
    transition: transform 0.3s ease;
    margin-bottom: 18px;
}

.metric-card:hover {
    transform: translateY(-7px);
}

.metric-card h2 {
    font-size: 34px;
    margin: 10px 0;
    color: white !important;
}

.metric-card p {
    color: #FFFFFF;
    margin: 0;
}

.blue {
    background: linear-gradient(
        135deg, #1D4ED8, #3B82F6
    );
}

.purple {
    background: linear-gradient(
        135deg, #6D28D9, #A855F7
    );
}

.green {
    background: linear-gradient(
        135deg, #047857, #10B981
    );
}

.orange {
    background: linear-gradient(
        135deg, #B45309, #F59E0B
    );
}

.info-card {
    background: #1E293B;
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #334155;
    margin-bottom: 20px;
    transition: 0.3s;
}

.info-card:hover {
    border-color: #38BDF8;
    box-shadow: 0 0 20px #38BDF820;
}

.result-card {
    padding: 30px;
    border-radius: 22px;
    text-align: center;
    margin: 20px 0;
    animation: appear 0.6s ease-in-out;
}

.result-card h1 {
    font-size: 48px;
    color: white !important;
}

.result-card p {
    font-size: 18px;
    color: white;
}

.pass-card {
    background: linear-gradient(
        135deg, #065F46, #10B981
    );
}

.fail-card {
    background: linear-gradient(
        135deg, #991B1B, #EF4444
    );
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(
        90deg, #2563EB, #7C3AED
    );
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 12px 22px;
    font-weight: 700;
    width: 100%;
    transition: 0.3s;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 25px #7C3AED60;
}

.footer {
    text-align: center;
    padding: 22px;
    color: #94A3B8;
    border-top: 1px solid #334155;
    margin-top: 40px;
    font-size: 13px;
}

@keyframes appear {
    from {
        opacity: 0;
        transform: translateY(12px);
    }

    to {
        opacity: 1;
        transform: translateY(0);
    }
}

</style>
""", unsafe_allow_html=True)


# =============================================
# LOAD PROJECT DATA
# =============================================

@st.cache_data
def load_dataset():

    return pd.read_csv(
        BASE / "data" / "students_clean.csv"
    )


@st.cache_data
def load_comparison():

    return pd.read_csv(
        BASE / "testing" / "model_comparison.csv"
    )


try:

    df = load_dataset()

    comparison = load_comparison()

    model_name = load_model()["model_name"]

    selected = comparison[
        comparison["Model"] == model_name
    ].iloc[0]

    accuracy_column = (
        "Accuracy"
        if "Accuracy" in comparison.columns
        else "Test Accuracy"
    )

except Exception as error:

    st.error(f"Unable to load project files: {error}")

    st.stop()


# =============================================
# HELPER FUNCTIONS
# =============================================

def hero(title, description):

    st.markdown(f"""
    <div class="hero">
        <h1>{title}</h1>
        <p>{description}</p>
    </div>
    """, unsafe_allow_html=True)


def metric_card(title, value, icon, colour):

    st.markdown(f"""
    <div class="metric-card {colour}">
        <p>{icon} {title}</p>
        <h2>{value}</h2>
    </div>
    """, unsafe_allow_html=True)


def info_card(title, description):

    st.markdown(f"""
    <div class="info-card">
        <h3>{title}</h3>
        <p>{description}</p>
    </div>
    """, unsafe_allow_html=True)


def style_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#FFFFFF"
    )

    return fig


# =============================================
# SIDEBAR NAVIGATION
# =============================================

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <h2>🎓 EduPredict AI</h2>
        <p>INTELLIGENT EDUCATION ANALYTICS</p>
    </div>
    """, unsafe_allow_html=True)

    st.caption("MAIN NAVIGATION")

    page = st.radio(
        "Navigate",
        [
            "🏠 Dashboard",
            "🎓 Student Prediction",
            "🚨 Early Warning",
            "📊 Data Analytics",
            "🤖 Model Performance",
            "ℹ️ About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.success("AI Model Online")

    st.caption("Selected Machine Learning Model")

    st.write(model_name)

    st.divider()

    st.caption("VERSION 2.0 • IMPROVED PROTOTYPE")

    st.caption("HDIT 21143 – Emerging Technologies")


# =============================================
# DASHBOARD PAGE
# =============================================

if page == "🏠 Dashboard":

    hero(
        "🎓 EduPredict AI",
        "Intelligent Student Performance Prediction "
        "and Academic Early Warning System"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        metric_card(
            "Student Records",
            len(df),
            "👥",
            "blue"
        )

    with col2:

        metric_card(
            "Model Accuracy",
            f"{selected[accuracy_column]:.2%}",
            "🎯",
            "purple"
        )

    with col3:

        metric_card(
            "Fail Recall",
            f"{selected['Fail Recall']:.2%}",
            "🛡️",
            "green"
        )

    with col4:

        metric_card(
            "Models Compared",
            len(comparison),
            "🤖",
            "orange"
        )

    st.subheader("📊 Academic Overview")

    left, right = st.columns(2)

    with left:

        result_count = (
            df["result"]
            .value_counts()
            .rename_axis("Result")
            .reset_index(name="Students")
        )

        fig = px.pie(
            result_count,
            names="Result",
            values="Students",
            hole=0.65,
            title="Student Result Distribution",
            color="Result",
            color_discrete_map={
                "Pass": "#10B981",
                "Fail": "#EF4444"
            }
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with right:

        fig = px.bar(
            comparison,
            x="Model",
            y=accuracy_column,
            color=accuracy_column,
            color_continuous_scale="Viridis",
            title="AI Model Accuracy Comparison"
        )

        fig.update_yaxes(
            range=[0, 1],
            tickformat=".0%"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.subheader("✨ Platform Capabilities")

    a, b, c = st.columns(3)

    with a:

        info_card(
            "🤖 AI Prediction",
            "Analyse academic indicators and "
            "estimate student performance."
        )

    with b:

        info_card(
            "🚨 Early Warning",
            "Identify potential academic risk "
            "and recommend timely support."
        )

    with c:

        info_card(
            "📈 Academic Analytics",
            "Explore student data and model "
            "performance using interactive charts."
        )


# =============================================
# STUDENT PREDICTION PAGE
# =============================================

elif page == "🎓 Student Prediction":

    hero(
        "🎯 Student Performance Prediction",
        "Enter academic information to generate "
        "an AI-supported performance assessment."
    )

    st.subheader("📝 Academic Information")

    with st.form("prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:

            study_hours = st.number_input(
                "📚 Daily Study Hours",
                min_value=0.0,
                max_value=24.0,
                value=3.0,
                step=0.5
            )

        with col2:

            attendance = st.number_input(
                "📅 Attendance Percentage",
                min_value=0.0,
                max_value=100.0,
                value=75.0,
                step=1.0
            )

        with col3:

            gpa = st.number_input(
                "⭐ Previous GPA",
                min_value=0.0,
                max_value=4.0,
                value=2.5,
                step=0.1
            )

        submitted = st.form_submit_button(
            "🚀 Generate AI Prediction",
            use_container_width=True
        )

    if submitted:

        try:

            result = predict_details(
                study_hours,
                attendance,
                gpa
            )

            result["study_hours"] = study_hours
            result["attendance"] = attendance
            result["gpa"] = gpa

            st.session_state["prediction"] = result

        except Exception as error:

            st.error(str(error))

    if "prediction" in st.session_state:

        result = st.session_state["prediction"]

        prediction = result["result"]

        card_class = (
            "pass-card"
            if prediction == "Pass"
            else "fail-card"
        )

        st.markdown(f"""
        <div class="result-card {card_class}">
            <p>AI PREDICTION RESULT</p>
            <h1>{prediction.upper()}</h1>
            <p>{result["risk"]}</p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:

            metric_card(
                "Estimated Pass Score",
                f"{result['pass_probability']:.1f}%",
                "✅",
                "green"
            )

        with col2:

            metric_card(
                "Estimated Failure Score",
                f"{result['fail_probability']:.1f}%",
                "⚠️",
                "orange"
            )

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=result["fail_probability"],
                number={"suffix": "%"},
                title={"text": "Academic Risk Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#6366F1"},
                    "steps": [
                        {
                            "range": [0, 30],
                            "color": "#10B981"
                        },
                        {
                            "range": [30, 60],
                            "color": "#F59E0B"
                        },
                        {
                            "range": [60, 100],
                            "color": "#EF4444"
                        }
                    ]
                }
            )
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.subheader("💡 Academic Recommendations")

        for recommendation in result["recommendations"]:

            st.info(recommendation)

        report = f"""
EDUPREDICT AI
STUDENT PERFORMANCE ASSESSMENT

Study Hours: {result['study_hours']}
Attendance: {result['attendance']}%
Previous GPA: {result['gpa']}

Predicted Result: {result['result']}
Risk Level: {result['risk']}

Estimated Failure Score:
{result['fail_probability']:.2f}%

Model: {result['model_name']}

Recommendations:
""" + "\n".join(result["recommendations"]) + """

This is a prototype assessment for academic
support, not a guaranteed examination outcome.
"""

        st.download_button(
            "📥 Download Prediction Report",
            data=report,
            file_name="EduPredict_Assessment.txt",
            mime="text/plain"
        )

        if st.button("🔄 Clear Prediction"):

            st.session_state.pop("prediction", None)

            st.rerun()

        st.caption(
            "Model scores are estimates and are not "
            "independently validated probabilities."
        )


# =============================================
# EARLY WARNING PAGE
# =============================================

elif page == "🚨 Early Warning":

    hero(
        "🚨 Academic Early Warning",
        "Identify potential academic difficulties "
        "and support timely intervention."
    )

    a, b, c = st.columns(3)

    with a:

        metric_card(
            "Low Risk",
            "0–<30%",
            "🟢",
            "green"
        )

    with b:

        metric_card(
            "Medium Risk",
            "30–<60%",
            "🟡",
            "orange"
        )

    with c:

        metric_card(
            "High Risk",
            "60–100%",
            "🔴",
            "purple"
        )

    if "prediction" not in st.session_state:

        st.info(
            "Go to Student Prediction and generate "
            "an assessment first."
        )

    else:

        result = st.session_state["prediction"]

        if result["risk"] == "High Risk":

            st.error(
                "High Risk: Academic support is recommended."
            )

        elif result["risk"] == "Medium Risk":

            st.warning(
                "Medium Risk: Monitor academic progress."
            )

        else:

            st.success(
                "Low Risk: Continue monitoring progress."
            )

        st.metric(
            "Estimated Academic Risk Score",
            f"{result['fail_probability']:.2f}%"
        )

        st.subheader("Recommended Intervention")

        for item in result["recommendations"]:

            st.write("✅", item)

    st.caption(
        "Risk thresholds are prototype design choices "
        "and require further validation."
    )


# =============================================
# DATA ANALYTICS PAGE
# =============================================

elif page == "📊 Data Analytics":

    hero(
        "📊 Student Data Analytics",
        "Explore academic indicators using "
        "interactive data visualizations."
    )

    a, b, c = st.columns(3)

    with a:

        metric_card(
            "Cleaned Records",
            len(df),
            "👥",
            "blue"
        )

    with b:

        metric_card(
            "Average Attendance",
            f"{df['attendance_pct'].mean():.1f}%",
            "📅",
            "green"
        )

    with c:

        metric_card(
            "Average GPA",
            f"{df['previous_gpa'].mean():.2f}",
            "⭐",
            "purple"
        )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            df,
            x="study_hours",
            color="result",
            title="Study Hours Distribution",
            color_discrete_map={
                "Pass": "#10B981",
                "Fail": "#EF4444"
            }
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with col2:

        fig = px.box(
            df,
            x="result",
            y="attendance_pct",
            color="result",
            title="Attendance by Academic Result",
            color_discrete_map={
                "Pass": "#10B981",
                "Fail": "#EF4444"
            }
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    fig = px.scatter(
        df,
        x="study_hours",
        y="previous_gpa",
        color="result",
        title="Study Hours vs Previous GPA",
        color_discrete_map={
            "Pass": "#10B981",
            "Fail": "#EF4444"
        }
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.subheader("📋 Cleaned Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    st.caption(
        "Descriptive statistics use available values. "
        "Missing values are handled by the ML pipeline."
    )


# =============================================
# MODEL PERFORMANCE PAGE
# =============================================

elif page == "🤖 Model Performance":

    hero(
        "🤖 Machine Learning Performance",
        "Evaluation and comparison of trained "
        "machine learning models."
    )

    a, b, c = st.columns(3)

    with a:

        metric_card(
            "Test Accuracy",
            f"{selected[accuracy_column]:.2%}",
            "🎯",
            "blue"
        )

    with b:

        metric_card(
            "Fail Recall",
            f"{selected['Fail Recall']:.2%}",
            "🛡️",
            "green"
        )

    with c:

        metric_card(
            "Fail F1 Score",
            f"{selected['Fail F1']:.2%}",
            "⭐",
            "purple"
        )

    st.success(
        f"Selected Model: {model_name}"
    )

    st.subheader("📊 Model Comparison")

    st.dataframe(
        comparison.round(4),
        use_container_width=True
    )

    fig = px.bar(
        comparison,
        x="Model",
        y=[
            accuracy_column,
            "Fail Recall",
            "Fail F1"
        ],
        barmode="group",
        title="Machine Learning Evaluation Metrics",
        color_discrete_sequence=[
            "#3B82F6",
            "#10B981",
            "#A855F7"
        ]
    )

    fig.update_yaxes(
        range=[0, 1],
        tickformat=".0%"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.subheader("🧩 Confusion Matrix")

    matrix_path = (
        BASE / "testing" / "confusion_matrix.png"
    )

    if matrix_path.exists():

        st.image(
            str(matrix_path),
            caption="Selected Model Confusion Matrix"
        )

    st.info(
        "The model was selected using training-data "
        "cross-validation F1 scores, rather than "
        "test accuracy alone."
    )


# =============================================
# ABOUT PROJECT PAGE
# =============================================

elif page == "ℹ️ About Project":

    hero(
        "ℹ️ About EduPredict AI",
        "Emerging Technologies – Research, "
        "Design and Evaluation Project"
    )

    info_card(
        "🎓 Project Overview",
        "EduPredict AI is an academic support prototype "
        "designed to identify potential academic risk "
        "using machine learning."
    )

    info_card(
        "🎯 Project Objective",
        "Support early identification of students "
        "who may require additional academic guidance."
    )

    info_card(
        "⚙️ Technologies",
        "Python • Streamlit • Scikit-learn • "
        "Pandas • Plotly • Joblib"
    )

    info_card(
        "🔒 Responsible AI",
        "Predictions should support academic guidance, "
        "not determine grades, admission or punishment. "
        "Human oversight remains necessary."
    )

    st.subheader("Project Information")

    st.write("**Institution:** ICST University Park")

    st.write("**Programme:** Higher Diploma in IT")

    st.write(
        "**Module:** HDIT 21143 – Emerging Technologies"
    )

    st.write("**Prototype Version:** 2.0")


# =============================================
# FOOTER
# =============================================

st.markdown("""
<div class="footer">
    🎓 EduPredict AI © 2026 |
    Emerging Technologies Group Project
    <br>
    Intelligent Analytics • Responsible AI •
    Academic Support
</div>
""", unsafe_allow_html=True)