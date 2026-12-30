import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

NUMERIC_FEATURES = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]


@st.cache_data
def load_data(path: str = "loandataset.csv") -> pd.DataFrame:
    """Load the loan dataset and add a binary target column."""
    df = pd.read_csv(path)
    df["Loan_Status_Num"] = df["Loan_Status"].map({"Y": 1, "N": 0})
    return df


@st.cache_resource
def train_model(df: pd.DataFrame):
    """Train the Logistic Regression pipeline matching RCA_Activity02.ipynb."""
    model_df = df.drop(columns=["Loan_ID", "Loan_Status"]).copy()
    X = model_df.drop(columns=["Loan_Status_Num"])
    y = model_df["Loan_Status_Num"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefs = pipeline.named_steps["classifier"].coef_[0]
    coef_df = pd.DataFrame(
        {
            "Feature": [
                name.replace("num__", "").replace("cat__", "")
                for name in feature_names
            ],
            "Coefficient": coefs,
        }
    ).sort_values("Coefficient", ascending=False)

    return pipeline, X_train, X_test, y_train, y_test, y_prob, coef_df


def compute_metrics(y_true, y_prob, threshold: float):
    """Compute classification metrics for a given probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "y_pred": y_pred,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "cm": confusion_matrix(y_true, y_pred),
    }


def render_sidebar(df: pd.DataFrame) -> float:
    """Render sidebar controls and project summary."""
    with st.sidebar:
        st.title("🏦 Loan Approval AI")
        st.caption("CIE2 – Activity 2 · Logistic Regression")
        st.divider()

        st.subheader("Decision Threshold")
        threshold = st.slider(
            "Approval Probability Cutoff",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help=(
                "Default is 0.50 (per Decision Log) to minimize false negatives "
                "so eligible applicants are not wrongly rejected."
            ),
        )
        st.caption(
            f"Applicants with predicted approval probability ≥ **{threshold:.0%}** "
            "are classified as **Approved**."
        )

        st.divider()
        st.subheader("Dataset Snapshot")
        total = len(df)
        approved = int((df["Loan_Status"] == "Y").sum())
        st.write(f"**Records:** {total:,}")
        st.write(f"**Approved:** {approved:,} ({approved / total:.1%})")
        st.write(f"**Rejected:** {total - approved:,} ({(total - approved) / total:.1%})")
        st.write("**Train / Test Split:** 80% / 20% (Stratified)")
    return threshold


def render_prediction_tab(pipeline: Pipeline, threshold: float):
    """Render the interactive single-applicant and batch prediction tab."""
    st.subheader("New Applicant Loan Prediction")
    st.write(
        "Enter an applicant's profile below to predict loan approval status and "
        "probability using the trained Logistic Regression pipeline."
    )

    with st.form("applicant_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("##### Applicant Profile")
            gender = st.selectbox("Gender", ["Male", "Female"], index=0)
            married = st.selectbox("Married", ["Yes", "No"], index=0)
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"], index=0)
            education = st.selectbox("Education", ["Graduate", "Not Graduate"], index=0)
            self_employed = st.selectbox("Self Employed", ["No", "Yes"], index=0)
            property_area = st.selectbox(
                "Property Area", ["Urban", "Semiurban", "Rural"], index=0
            )

        with col2:
            st.markdown("##### Financial & Credit Details")
            applicant_income = st.number_input(
                "Applicant Income ($/month)",
                min_value=0,
                max_value=100000,
                value=6000,
                step=250,
            )
            coapplicant_income = st.number_input(
                "Coapplicant Income ($/month)",
                min_value=0,
                max_value=100000,
                value=2000,
                step=250,
            )
            loan_amount = st.number_input(
                "Loan Amount (in thousands)",
                min_value=1,
                max_value=1000,
                value=120,
                step=5,
            )
            loan_term = st.selectbox(
                "Loan Amount Term (months)",
                [360, 180, 240, 120, 300, 480, 84, 60, 36, 12],
                index=0,
            )
            credit_history = st.selectbox(
                "Credit History",
                options=[1.0, 0.0],
                format_func=lambda x: "1.0 — Meets Guidelines" if x == 1.0 else "0.0 — Does Not Meet Guidelines",
                index=0,
            )

        submitted = st.form_submit_button(
            "Predict Loan Status", type="primary", width="stretch"
        )

    applicant_df = pd.DataFrame(
        [
            {
                "Gender": gender,
                "Married": married,
                "Dependents": dependents,
                "Education": education,
                "Self_Employed": self_employed,
                "ApplicantIncome": applicant_income,
                "CoapplicantIncome": coapplicant_income,
                "LoanAmount": loan_amount,
                "Loan_Amount_Term": float(loan_term),
                "Credit_History": credit_history,
                "Property_Area": property_area,
            }
        ]
    )

    prob = float(pipeline.predict_proba(applicant_df)[0][1])
    approved = prob >= threshold

    res_col1, res_col2, res_col3 = st.columns([1.2, 1, 1])
    with res_col1:
        if approved:
            st.success(f"### ✅ Loan Status: APPROVED")
        else:
            st.error(f"### ❌ Loan Status: REJECTED")
    with res_col2:
        st.metric("Approval Probability", f"{prob:.2%}")
    with res_col3:
        st.metric("Decision Cutoff", f"{threshold:.0%}")

    st.progress(min(max(prob, 0.0), 1.0), text=f"Confidence towards Approval: {prob:.1%}")

    if submitted:
        st.toast("Prediction updated for applicant profile.", icon="🏦")

    with st.expander("📦 Batch Prediction (Upload CSV)"):
        st.write(
            "Upload a CSV containing the same feature columns as `loandataset.csv` "
            "(without `Loan_Status`) to score multiple applicants at once."
        )
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            required_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
            missing_cols = [c for c in required_cols if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Missing required columns: {', '.join(missing_cols)}")
            else:
                batch_probs = pipeline.predict_proba(batch_df[required_cols])[:, 1]
                out_df = batch_df.copy()
                out_df["Approval_Probability"] = np.round(batch_probs, 4)
                out_df["Predicted_Status"] = np.where(
                    batch_probs >= threshold, "Approved", "Rejected"
                )
                st.dataframe(out_df, width="stretch")
                st.download_button(
                    "Download Predictions CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="loan_predictions.csv",
                    mime="text/csv",
                )


def render_performance_tab(y_test, y_prob, coef_df: pd.DataFrame, threshold: float):
    """Render model evaluation metrics, confusion matrix, ROC curve, and coefficients."""
    metrics = compute_metrics(y_test, y_prob, threshold)

    st.subheader("Model Evaluation (Test Set — 20% Split)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    m2.metric("Precision", f"{metrics['precision']:.4f}")
    m3.metric("Recall", f"{metrics['recall']:.4f}")
    m4.metric("F1 Score", f"{metrics['f1']:.4f}")
    m5.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("##### Confusion Matrix")
        cm = metrics["cm"]
        labels = ["Rejected", "Approved"]
        cm_rows = []
        for i, actual in enumerate(labels):
            for j, pred in enumerate(labels):
                cm_rows.append({"Actual": actual, "Predicted": pred, "Count": int(cm[i, j])})
        cm_df = pd.DataFrame(cm_rows)

        heatmap = (
            alt.Chart(cm_df)
            .mark_rect()
            .encode(
                x=alt.X("Predicted:N", sort=labels),
                y=alt.Y("Actual:N", sort=labels),
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues")),
                tooltip=["Actual", "Predicted", "Count"],
            )
            .properties(height=320)
        )
        text = (
            alt.Chart(cm_df)
            .mark_text(fontSize=18, fontWeight="bold")
            .encode(
                x=alt.X("Predicted:N", sort=labels),
                y=alt.Y("Actual:N", sort=labels),
                text="Count:Q",
                color=alt.condition(
                    alt.datum.Count > cm.max() / 2,
                    alt.value("white"),
                    alt.value("#1f2937"),
                ),
            )
        )
        st.altair_chart(heatmap + text, width="stretch")

    with col_right:
        st.markdown("##### ROC Curve")
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_df = pd.DataFrame({"FPR": fpr, "TPR": tpr})
        diag_df = pd.DataFrame({"FPR": [0.0, 1.0], "TPR": [0.0, 1.0]})

        roc_line = (
            alt.Chart(roc_df)
            .mark_line(color="#2563eb", strokeWidth=3)
            .encode(
                x=alt.X("FPR:Q", title="False Positive Rate"),
                y=alt.Y("TPR:Q", title="True Positive Rate"),
                tooltip=[
                    alt.Tooltip("FPR:Q", format=".3f"),
                    alt.Tooltip("TPR:Q", format=".3f"),
                ],
            )
            .properties(height=320)
        )
        diag_line = (
            alt.Chart(diag_df)
            .mark_line(strokeDash=[5, 5], color="#9ca3af")
            .encode(x="FPR:Q", y="TPR:Q")
        )
        st.altair_chart(roc_line + diag_line, width="stretch")

    col_coef, col_rep = st.columns([1.3, 1])

    with col_coef:
        st.markdown("##### Feature Coefficients (Logistic Regression)")
        coef_chart_df = coef_df.copy()
        coef_chart_df["Direction"] = np.where(
            coef_chart_df["Coefficient"] >= 0, "Positive (Approves)", "Negative (Rejects)"
        )
        coef_chart = (
            alt.Chart(coef_chart_df)
            .mark_bar()
            .encode(
                x=alt.X("Coefficient:Q", title="Log-Odds Coefficient"),
                y=alt.Y("Feature:N", sort="-x", title=None),
                color=alt.Color(
                    "Direction:N",
                    scale=alt.Scale(
                        domain=["Positive (Approves)", "Negative (Rejects)"],
                        range=["#16a34a", "#dc2626"],
                    ),
                ),
                tooltip=["Feature", alt.Tooltip("Coefficient:Q", format=".4f")],
            )
            .properties(height=380)
        )
        st.altair_chart(coef_chart, width="stretch")

    with col_rep:
        st.markdown("##### Classification Report")
        report = classification_report(
            y_test,
            metrics["y_pred"],
            target_names=["Rejected", "Approved"],
            output_dict=True,
            zero_division=0,
        )
        report_df = pd.DataFrame(report).transpose().round(4)
        st.dataframe(report_df, width="stretch")

        st.markdown("##### Actual vs. Predicted (Test Records)")
        avp_df = pd.DataFrame(
            {
                "Record": np.arange(len(y_test)),
                "Actual": y_test.values,
                "Predicted": metrics["y_pred"],
                "Match": np.where(y_test.values == metrics["y_pred"], "Correct", "Mismatch"),
            }
        )
        st.caption(
            f"Correctly classified **{(avp_df['Match'] == 'Correct').sum()}** "
            f"of **{len(avp_df)}** test records."
        )
        st.dataframe(avp_df.head(20), width="stretch", height=210)


def render_explorer_tab(df: pd.DataFrame):
    """Render interactive dataset exploration and visualizations."""
    st.subheader("Dataset Explorer")

    f1, f2, f3 = st.columns(3)
    with f1:
        area_filter = st.multiselect(
            "Property Area",
            options=sorted(df["Property_Area"].dropna().unique()),
            default=sorted(df["Property_Area"].dropna().unique()),
        )
    with f2:
        edu_filter = st.multiselect(
            "Education",
            options=sorted(df["Education"].dropna().unique()),
            default=sorted(df["Education"].dropna().unique()),
        )
    with f3:
        status_filter = st.multiselect(
            "Loan Status",
            options=["Y", "N"],
            default=["Y", "N"],
            format_func=lambda x: "Approved (Y)" if x == "Y" else "Rejected (N)",
        )

    filtered = df[
        df["Property_Area"].isin(area_filter)
        & df["Education"].isin(edu_filter)
        & df["Loan_Status"].isin(status_filter)
    ]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filtered Records", f"{len(filtered):,}")
    c2.metric(
        "Approval Rate",
        f"{(filtered['Loan_Status'] == 'Y').mean():.1%}" if len(filtered) else "0.0%",
    )
    c3.metric(
        "Median Income",
        f"${filtered['ApplicantIncome'].median():,.0f}" if len(filtered) else "$0",
    )
    c4.metric(
        "Median Loan Amount",
        f"${filtered['LoanAmount'].median():,.0f}k"
        if filtered["LoanAmount"].notna().any()
        else "$0",
    )

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("##### Loan Approval Distribution")
        dist_df = (
            filtered.assign(
                Status=filtered["Loan_Status"].map({"Y": "Approved", "N": "Rejected"})
            )
            .groupby("Status", as_index=False)
            .size()
            .rename(columns={"size": "Applicants"})
        )
        dist_chart = (
            alt.Chart(dist_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Status:N", title="Loan Status"),
                y=alt.Y("Applicants:Q", title="Number of Applicants"),
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(
                        domain=["Approved", "Rejected"], range=["#16a34a", "#dc2626"]
                    ),
                    legend=None,
                ),
                tooltip=["Status", "Applicants"],
            )
            .properties(height=300)
        )
        st.altair_chart(dist_chart, width="stretch")

    with chart_col2:
        st.markdown("##### Applicant Income vs. Loan Amount")
        scatter_df = filtered.dropna(subset=["LoanAmount"]).assign(
            Status=filtered["Loan_Status"].map({"Y": "Approved", "N": "Rejected"})
        )
        scatter_chart = (
            alt.Chart(scatter_df)
            .mark_circle(size=55, opacity=0.7)
            .encode(
                x=alt.X("ApplicantIncome:Q", title="Applicant Income"),
                y=alt.Y("LoanAmount:Q", title="Loan Amount (thousands)"),
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(
                        domain=["Approved", "Rejected"], range=["#16a34a", "#dc2626"]
                    ),
                ),
                tooltip=[
                    "Loan_ID",
                    "ApplicantIncome",
                    "CoapplicantIncome",
                    "LoanAmount",
                    "Credit_History",
                    "Property_Area",
                    "Status",
                ],
            )
            .interactive()
            .properties(height=300)
        )
        st.altair_chart(scatter_chart, width="stretch")

    st.markdown("##### Dataset Preview")
    st.dataframe(
        filtered.drop(columns=["Loan_Status_Num"]),
        width="stretch",
        height=300,
    )


def render_about_tab():
    """Render project overview, pipeline details, and decision log."""
    st.subheader("Project Overview & Decision Log")
    st.markdown(
        """
        **CIE2 – Activity 2: Loan Approval Prediction using Logistic Regression**

        This application wraps the end-to-end Scikit-learn pipeline from `RCA_Activity02.ipynb`
        into an interactive Streamlit dashboard ready for deployment on Streamlit Community Cloud.

        #### Preprocessing & Modeling Pipeline
        1. **Numeric Features** (`ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`):
           - Median imputation (`SimpleImputer(strategy="median")`)
           - Standardization (`StandardScaler()`)
        2. **Categorical Features** (`Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `Property_Area`):
           - Most-frequent imputation (`SimpleImputer(strategy="most_frequent")`)
           - One-hot encoding (`OneHotEncoder(handle_unknown="ignore")`)
        3. **Classifier**:
           - `LogisticRegression(max_iter=1000, random_state=42)` trained on an 80/20 stratified split.

        #### Decision Log
        > A decision threshold of **0.50** was selected because it helps identify most approved loan
        > applications correctly, reducing false negatives so eligible applicants are not wrongly rejected.
        """
    )


def main():
    df = load_data("loandataset.csv")
    pipeline, _, X_test, _, y_test, y_prob, coef_df = train_model(df)
    threshold = render_sidebar(df)

    st.title("🏦 Loan Approval Prediction Dashboard")
    st.caption(
        "Interactive Logistic Regression model for predicting loan eligibility, "
        "evaluating model performance, and exploring applicant data."
    )

    tab_predict, tab_perf, tab_explore, tab_about = st.tabs(
        [
            "🔮 Predict Loan Approval",
            "📊 Model Performance",
            "🔍 Data Explorer",
            "📝 About & Decision Log",
        ]
    )

    with tab_predict:
        render_prediction_tab(pipeline, threshold)

    with tab_perf:
        render_performance_tab(y_test, y_prob, coef_df, threshold)

    with tab_explore:
        render_explorer_tab(df)

    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()
