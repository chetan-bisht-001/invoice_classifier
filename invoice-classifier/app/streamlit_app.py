import json
import os
import sys
import time
from pathlib import Path

# Setup project root import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Import app modules
from app.model_loader import load_model, is_loaded, predict
from app.preprocess import clean_text

# ---------------------------------------------------------------------------
# Styling and Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Invoice Expense Classifier",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom premium styling
st.markdown(
    """
    <style>
    /* Main Layout Styling */
    .main {
        background-color: #0f111a;
        color: #e2e8f0;
        font-family: 'Inter', sans-serif;
    }
    
    /* Title & Headers */
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1.2rem;
        color: #94a3b8;
        margin-bottom: 2rem;
    }
    
    /* Cards and Glassmorphism */
    .metric-card {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(8.5px);
        -webkit-backdrop-filter: blur(8.5px);
        margin-bottom: 1rem;
    }
    .metric-title {
        color: #94a3b8;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #ffffff;
    }
    .metric-sub {
        font-size: 0.85rem;
        color: #10b981;
        margin-top: 0.25rem;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem 0;
        font-size: 0.85rem;
        color: #4b5563;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        margin-top: 4rem;
    }
    
    /* Streamlit overrides */
    div[data-testid="stMetricValue"] {
        font-size: 2.5rem;
        font-weight: 700;
    }
    div[data-testid="stSidebar"] {
        background-color: #0b0d16;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Path resolutions
# ---------------------------------------------------------------------------
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
DATA_PATH = PROJECT_ROOT / "data" / "invoice_expense_classification_dataset_1000.csv"


# Helper to load metrics
def load_metrics_file():
    if METRICS_PATH.exists():
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


# Load model at start
if not is_loaded():
    try:
        load_model()
    except Exception as e:
        pass

# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
st.sidebar.image(
    "https://img.icons8.com/duola/100/bill.png",
    width=80,
)
st.sidebar.markdown(
    "<h2 style='color: white; margin-top:0;'>Invoice Classifier</h2>",
    unsafe_allow_html=True,
)
st.sidebar.write("Machine learning pipeline for automatic expense classification.")

menu = st.sidebar.radio(
    "Navigation",
    ["Predict Invoice", "Performance & Metrics", "Model Training Panel"],
)

st.sidebar.markdown("---")
# Quick Status Widget
st.sidebar.subheader("System Status")
if is_loaded():
    st.sidebar.success("● Classifier Model Ready")
    metrics_data = load_metrics_file()
    if metrics_data:
        st.sidebar.metric(
            label="Current Accuracy",
            value=f"{metrics_data.get('test_accuracy_pct', 0.0)}%",
        )
else:
    st.sidebar.warning("⚠ Model Not Loaded")

# ---------------------------------------------------------------------------
# Main Content
# ---------------------------------------------------------------------------
st.markdown(
    "<div class='main-title'>Smart Invoice Classifier</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='subtitle'>Analyze, classify, and optimize your organization's business expenses instantly.</div>",
    unsafe_allow_html=True,
)

# --- TAB 1: PREDICT INVOICE ---
if menu == "Predict Invoice":
    st.header("🔮 Interactive Predictions")

    sub_tab1, sub_tab2 = st.tabs(
        ["Single Invoice Text", "Batch File Upload (CSV)"]
    )

    with sub_tab1:
        st.markdown(
            "Enter raw invoice line items, merchant descriptions, or payment notes below to classify them in real-time."
        )

        input_text = st.text_input(
            "Invoice Description",
            placeholder="e.g. AWS monthly cloud hosting bill for development servers",
        )

        if input_text:
            cleaned = clean_text(input_text)
            if not cleaned:
                st.error("Input text is empty or contains no valid terms.")
            elif not is_loaded():
                st.warning(
                    "Model is not loaded. Please go to the 'Model Training Panel' to train the model first."
                )
            else:
                with st.spinner("Classifying..."):
                    time.sleep(0.1)  # tiny delay for smooth animation feel
                    category, confidence = predict(cleaned)

                # Visual presentation of results
                col1, col2 = st.columns([1, 1])

                with col1:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-title">Predicted Category</div>
                            <div class="metric-value" style="color: #3b82f6;">{category}</div>
                            <div class="metric-sub">Processed: '{cleaned}'</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                with col2:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-title">Confidence Score</div>
                            <div class="metric-value" style="color: #10b981;">{confidence * 100:.1f}%</div>
                            <div class="metric-sub">Probability threshold met</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                # Confidence gauge
                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=confidence * 100,
                        domain={"x": [0, 1], "y": [0, 1]},
                        title={"text": "Classification Confidence"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#8b5cf6"},
                            "steps": [
                                {"range": [0, 50], "color": "#f43f5e"},
                                {"range": [50, 80], "color": "#f59e0b"},
                                {"range": [80, 100], "color": "#10b981"},
                            ],
                        },
                    )
                )
                fig.update_layout(
                    height=250,
                    margin=dict(l=20, r=20, t=40, b=20),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"color": "white"},
                )
                st.plotly_chart(fig, use_container_width=True)

    with sub_tab2:
        st.markdown(
            "Upload a CSV file containing raw descriptions to perform high-throughput bulk classification."
        )

        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

        if uploaded_file is not None:
            try:
                df_upload = pd.read_csv(uploaded_file)
                st.success("File uploaded successfully!")

                # Let user pick column
                col_options = list(df_upload.columns)
                text_col = st.selectbox(
                    "Select the column containing invoice text/descriptions",
                    col_options,
                )

                if st.button("Process Batch Predictions", type="primary"):
                    if not is_loaded():
                        st.error("Model is not loaded. Train the model first.")
                    else:
                        with st.spinner("Processing batch..."):
                            predictions = []
                            confidences = []

                            for text in df_upload[text_col]:
                                cleaned = clean_text(str(text))
                                if cleaned:
                                    cat, conf = predict(cleaned)
                                else:
                                    cat, conf = "Unclassified", 0.0
                                predictions.append(cat)
                                confidences.append(conf)

                            df_upload["Predicted Category"] = predictions
                            df_upload["Confidence"] = confidences

                        st.subheader("Preview Results")
                        st.dataframe(df_upload.head(100), use_container_width=True)

                        # Download link
                        csv_data = df_upload.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="📥 Download Annotated CSV",
                            data=csv_data,
                            file_name="invoice_predictions.csv",
                            mime="text/csv",
                        )

                        # Distribution plot
                        fig_dist = px.histogram(
                            df_upload,
                            x="Predicted Category",
                            title="Batch Prediction Distribution",
                            color="Predicted Category",
                            color_discrete_sequence=px.colors.qualitative.Safe,
                        )
                        fig_dist.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            font={"color": "white"},
                        )
                        st.plotly_chart(fig_dist, use_container_width=True)

            except Exception as e:
                st.error(f"Error parsing file: {e}")

# --- TAB 2: PERFORMANCE & METRICS ---
elif menu == "Performance & Metrics":
    st.header("📊 Model Performance Analytics")

    metrics_data = load_metrics_file()

    if not metrics_data:
        st.info(
            "No metrics found. Please go to the 'Model Training Panel' and train the model."
        )
    else:
        # Top KPI stats cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Test Accuracy</div>
                    <div class="metric-value" style="color: #10b981;">{metrics_data.get('test_accuracy_pct', 0.0)}%</div>
                    <div class="metric-sub">Held-out test set</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">CV Accuracy</div>
                    <div class="metric-value" style="color: #6366f1;">{metrics_data.get('cv_accuracy', 0.0)*100:.2f}%</div>
                    <div class="metric-sub">5-Fold Stratified CV</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Optimized Model</div>
                    <div class="metric-value" style="color: #f59e0b; font-size:1.6rem; padding: 0.4rem 0;">{metrics_data.get('best_model', 'N/A')}</div>
                    <div class="metric-sub">Selected best candidate</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col4:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Feature Space</div>
                    <div class="metric-value" style="color: #ec4899;">{metrics_data.get('vocab_size', 0):,}</div>
                    <div class="metric-sub">Total tokens extracted</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Plot 1: Model Comparison during Training
        st.subheader("🏆 Model Selection Benchmark")
        cv_res = metrics_data.get("cv_results", {})
        if cv_res:
            models_list = list(cv_res.keys())
            accs = [cv_res[m]["mean"] * 100 for m in models_list]
            stds = [cv_res[m]["std"] * 100 for m in models_list]

            fig_comp = go.Figure(
                data=[
                    go.Bar(
                        x=models_list,
                        y=accs,
                        error_y=dict(type="data", array=stds, visible=True),
                        marker_color=["#3b82f6" if m != metrics_data.get("best_model") else "#10b981" for m in models_list],
                    )
                ]
            )
            fig_comp.update_layout(
                title="Cross-Validation Accuracy Comparison (Higher is Better)",
                yaxis_title="Accuracy (%)",
                xaxis_title="Classifier Candidate",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "white"},
            )
            st.plotly_chart(fig_comp, use_container_width=True)

        # Plot 2: Confusion Matrix & Class Statistics
        c1, c2 = st.columns(2)

        with c1:
            st.subheader("Confusion Matrix")
            cm = metrics_data.get("confusion_matrix", [])
            labels = metrics_data.get("labels", [])
            if cm and labels:
                fig_cm = px.imshow(
                    cm,
                    x=labels,
                    y=labels,
                    labels=dict(x="Predicted Category", y="True Category", color="Instances"),
                    color_continuous_scale="Viridis",
                    text_auto=True,
                )
                fig_cm.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "white"},
                )
                st.plotly_chart(fig_cm, use_container_width=True)

        with c2:
            st.subheader("Per-Class Precision & Recall")
            rep = metrics_data.get("classification_report", {})
            if rep:
                classes = []
                precision = []
                recall = []
                f1_score = []

                for k, v in rep.items():
                    if k in [
                        "accuracy",
                        "macro avg",
                        "weighted avg",
                    ] or not isinstance(v, dict):
                        continue
                    classes.append(k)
                    precision.append(v.get("precision", 0) * 100)
                    recall.append(v.get("recall", 0) * 100)
                    f1_score.append(v.get("f1-score", 0) * 100)

                fig_rep = go.Figure()
                fig_rep.add_trace(
                    go.Bar(
                        x=classes,
                        y=precision,
                        name="Precision",
                        marker_color="#3b82f6",
                    )
                )
                fig_rep.add_trace(
                    go.Bar(
                        x=classes, y=recall, name="Recall", marker_color="#10b981"
                    )
                )
                fig_rep.add_trace(
                    go.Bar(
                        x=classes,
                        y=f1_score,
                        name="F1-Score",
                        marker_color="#8b5cf6",
                    )
                )

                fig_rep.update_layout(
                    barmode="group",
                    title="Classification Metrics per Expense Class",
                    yaxis_title="Score (%)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "white"},
                )
                st.plotly_chart(fig_rep, use_container_width=True)

        # Full Class Report Table
        st.subheader("Full Classification Report Details")
        rep_df = pd.DataFrame(rep).transpose()
        st.dataframe(rep_df.style.format(precision=4), use_container_width=True)

# --- TAB 3: MODEL TRAINING PANEL ---
elif menu == "Model Training Panel":
    st.header("⚙ Machine Learning Operations & Training")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Pipeline Automation")
        st.write(
            "This interface lets you orchestrate the text preprocessing, FeatureUnion extraction, "
            "cross-validation benchmark testing, and model fitting."
        )

        st.markdown(
            """
            - **Data Pipeline**: Loads `data/invoice_expense_classification_dataset_1000.csv`.
            - **Vectorization**: Transforms text using custom Word + Char TF-IDF FeatureUnion.
            - **Model Selection**: Fits 4 different classifiers under a 5-Fold Stratified Cross-Validation regime.
            - **Optimization**: Performs a Hyper-parameter grid search on the best candidate.
            - **Saves Artifacts**: Automatically updates `vectorizer.pkl`, `model.pkl`, and `metrics.json`.
            """
        )

        if st.button("🚀 Run Pipeline & Optimize Model", type="primary"):
            # Import train function or run as a sub-process
            import subprocess

            log_area = st.empty()
            log_text = "Starting training process...\n"
            log_area.code(log_text)

            with st.spinner("Executing end-to-end model training..."):
                try:
                    process = subprocess.Popen(
                        [sys.executable, str(PROJECT_ROOT / "training" / "train.py")],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        cwd=str(PROJECT_ROOT),
                    )

                    while True:
                        output = process.stdout.readline()
                        if output == "" and process.poll() is not None:
                            break
                        if output:
                            log_text += output
                            log_area.code(log_text)

                    rc = process.poll()
                    if rc == 0:
                        st.success("🎉 Model training successfully completed!")
                        # Reload models
                        load_model()
                        st.balloons()
                    else:
                        st.error(f"Training failed with exit code: {rc}")
                except Exception as e:
                    st.error(f"Exception during training execution: {e}")

    with col2:
        st.subheader("Dataset Operations")
        st.write("If you need to regenerate the dataset from scratch:")

        if st.button("🔄 Regenerate Base Dataset (1,000 Samples)"):
            import subprocess

            with st.spinner("Generating dataset..."):
                try:
                    res = subprocess.run(
                        [
                            sys.executable,
                            str(PROJECT_ROOT / "data" / "generate_data.py"),
                        ],
                        capture_output=True,
                        text=True,
                        cwd=str(PROJECT_ROOT / "data"),
                    )
                    if res.returncode == 0:
                        st.success("Successfully generated base dataset!")
                        st.text(res.stdout)
                    else:
                        st.error("Failed to generate dataset.")
                        st.code(res.stderr)
                except Exception as e:
                    st.error(f"Exception: {e}")

        # Show dataset statistics if exists
        if DATA_PATH.exists():
            st.markdown("---")
            st.subheader("Dataset Overview")
            df_stat = pd.read_csv(DATA_PATH)
            st.write(f"Total Rows: **{len(df_stat):,}**")
            st.dataframe(
                df_stat["category"].value_counts().to_frame(),
                use_container_width=True,
            )

# Footer
st.markdown(
    """
    <div class="footer">
        Invoice Classifier System • Built with Streamlit, scikit-learn & Plotly • 2026
    </div>
    """,
    unsafe_allow_html=True,
)
