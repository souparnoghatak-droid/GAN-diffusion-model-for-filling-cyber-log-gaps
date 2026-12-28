
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from imputer import load_model, fill_gaps


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Cyber Log Gap Filler",
    page_icon="🔐",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MAX_ROWS = 5000


# --------------------------------------------------
# 2. CUSTOM CSS
# --------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background-color: #f3f7fc;
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    h1, h2, h3 {
        color: #163b65;
    }

    p, label, .stMarkdown {
        color: #344b63;
    }

    div.stButton > button {
        background-color: #1769aa;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.55rem 1.2rem;
        font-weight: 600;
    }

    div.stButton > button:hover {
        background-color: #10558e;
        color: white;
    }

    div[data-testid="stFileUploader"] {
        background-color: white;
        border: 1px solid #d8e4f0;
        border-radius: 10px;
        padding: 15px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #d8e4f0;
        border-radius: 8px;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #d8e4f0;
        padding: 15px;
        border-radius: 10px;
    }

    hr {
        border-color: #d8e4f0;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# 3. LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def get_model():
    model_path = BASE_DIR / "model.pt"

    if not model_path.exists():
        raise FileNotFoundError(
            "model.pt was not found in the project folder."
        )

    return load_model(str(model_path))


try:
    codec, den, ref = get_model()
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()


# --------------------------------------------------
# 4. HELPER FUNCTIONS
# --------------------------------------------------

# --------------------------------------------------
# 4. HELPER FUNCTIONS
# --------------------------------------------------

def read_csv_bytes(data):
    """Read only the first 5000 rows from an uploaded CSV."""

    df = pd.read_csv(
        io.BytesIO(data),
        skip_blank_lines=False,
        nrows=MAX_ROWS,
        low_memory=False
    )

    # Remove extra spaces from column names
    df.columns = df.columns.astype(str).str.strip()

    return df


def check_dataset(df, required_columns):
    """Validate the uploaded dataset."""

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        return (
            False,
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    if len(df) < 64:
        return (
            False,
            "The dataset must contain at least 64 rows."
        )

    if len(df) > MAX_ROWS:
        return (
            False,
            f"Maximum allowed rows: {MAX_ROWS}."
        )

    return True, ""


def categorical_accuracy(original, reconstructed, columns, indices):
    """Calculate exact categorical accuracy on hidden rows."""

    scores = []

    for col in columns:
        if col not in original.columns:
            continue

        actual = (
            original.loc[indices, col]
            .astype("string")
            .str.strip()
        )

        predicted = (
            reconstructed.loc[indices, col]
            .astype("string")
            .str.strip()
        )

        valid = actual.notna() & predicted.notna()

        if valid.sum() == 0:
            continue

        score = (
            actual[valid] == predicted[valid]
        ).mean()

        scores.append(float(score))

    if not scores:
        return None

    return float(np.mean(scores))


def numerical_metrics(original, reconstructed, columns, indices):
    """Calculate MAE and RMSE on hidden numerical values."""

    actual_values = []
    predicted_values = []

    for col in columns:
        if col not in original.columns:
            continue

        actual = pd.to_numeric(
            original.loc[indices, col],
            errors="coerce"
        )

        predicted = pd.to_numeric(
            reconstructed.loc[indices, col],
            errors="coerce"
        )

        valid = (
            np.isfinite(actual)
            & np.isfinite(predicted)
        )

        if valid.sum() == 0:
            continue

        actual_values.extend(actual[valid].tolist())
        predicted_values.extend(predicted[valid].tolist())

    if not actual_values:
        return None, None

    actual_array = np.array(actual_values, dtype=float)
    predicted_array = np.array(predicted_values, dtype=float)

    errors = actual_array - predicted_array

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    return mae, rmse

# --------------------------------------------------
# 5. HEADER
# --------------------------------------------------

st.title("🔐 Cyber Log Gap Filler")

st.markdown(
    """
    ### AI-Powered Cybersecurity Log Reconstruction

    Reconstruct missing values in cybersecurity event logs
    using diffusion-based and hybrid GAN + diffusion models.
    """
)

st.warning(
    "Reconstructed log values are AI-generated estimates. "
    "They should not be treated as verified security evidence. "
    "Rows containing reconstructed values are marked as synthetic."
)

st.divider()


# --------------------------------------------------
# 6. MODEL INFORMATION
# --------------------------------------------------

st.subheader("Model Information")

required_columns = codec.required_columns()

st.write("Required dataset columns:")
st.code(", ".join(required_columns))

if ref is None:
    st.info(
        "Your current checkpoint contains a Diffusion model only. "
        "Train and save a Hybrid GAN + Diffusion checkpoint "
        "to enable the hybrid option."
    )


# --------------------------------------------------
# 7. INPUT DATASET
# --------------------------------------------------


# --------------------------------------------------
# 7. INPUT DATASET
# --------------------------------------------------

st.divider()
st.header("1. Upload Cybersecurity Logs")

uploaded = st.file_uploader(
    "Choose your CSV file",
    type=["csv"],
    key="main_upload",
    help="Upload a cybersecurity log CSV file."
)

use_sample = st.checkbox("Use sample dataset instead")

df = None

if uploaded is not None:
    try:
        st.write("File selected:", uploaded.name)
        st.write(
            "File size:",
            round(uploaded.size / (1024 * 1024), 2),
            "MB"
        )

        df = read_csv_bytes(uploaded.getvalue())
        st.success("CSV uploaded and read successfully!")

    except Exception as e:
        st.error(f"File reading failed: {e}")

elif use_sample:
    sample_path = BASE_DIR / "sample_gaps.csv"

    if sample_path.exists():
        try:
            df = pd.read_csv(sample_path)
            st.success("Sample dataset loaded successfully!")
        except Exception as e:
            st.error(f"Sample loading failed: {e}")
    else:
        st.error("sample_gaps.csv not found.")

if df is not None:
    st.subheader("Dataset Preview")
    st.write(f"Rows: {len(df)} | Columns: {len(df.columns)}")
    st.dataframe(df.head(100), use_container_width=True)


# --------------------------------------------------
# 8. DATASET PREVIEW
# --------------------------------------------------

if df is not None:

    if len(df) > MAX_ROWS:
        st.warning(
            f"Only the first {MAX_ROWS} rows will be processed."
        )
        df = df.head(MAX_ROWS).copy()

    st.subheader("Dataset Preview")

    st.write(
        f"Rows: {len(df)} | Columns: {len(df.columns)}"
    )

    st.dataframe(
        df.head(200),
        use_container_width=True,
        height=300
    )

    valid, message = check_dataset(
        df,
        required_columns
    )

    if not valid:
        st.error(message)


# --------------------------------------------------
# 9. MODEL SELECTION AND GAP FILLING
# --------------------------------------------------

st.divider()
st.header("2. Reconstruction Settings")

model_options = ["Diffusion Model"]

if ref is not None:
    model_options.append("Hybrid GAN + Diffusion Model")

selected_model = st.selectbox(
    "Select Model Architecture",
    model_options
)

samples = st.slider(
    "Samples to Average",
    min_value=1,
    max_value=5,
    value=3,
    help=(
        "Number of diffusion sampling runs to average. "
        "Higher values take longer to process."
    )
)

st.caption(
    "Samples to Average controls repeated sampling. "
    "It does not select the number of different models."
)

run_reconstruction = st.button(
    "Fill Missing Log Values",
    use_container_width=True
)


# --------------------------------------------------
# 10. RUN RECONSTRUCTION
# --------------------------------------------------

if run_reconstruction:

    if df is None:
        st.error("Please upload a CSV or select the sample dataset.")

    else:

        valid, message = check_dataset(
            df,
            required_columns
        )

        if not valid:
            st.error(message)

        else:

            selected_ref = (
                ref
                if selected_model == "Hybrid GAN + Diffusion Model"
                else None
            )

            try:
                progress_bar = st.progress(
                    0,
                    text="Preparing dataset..."
                )

                result = fill_gaps(
                    df.copy(),
                    codec,
                    den,
                    selected_ref,
                    samples,
                    progress=lambda p: progress_bar.progress(
                        min(int(p * 100), 100),
                        text="Generating missing log events..."
                    )
                )

                progress_bar.progress(
                    100,
                    text="Reconstruction completed!"
                )

                st.session_state["main_result"] = result
                st.session_state["main_model"] = selected_model
                st.session_state["main_samples"] = samples

                st.success("Log reconstruction completed successfully!")

            except Exception as e:
                st.error(f"Reconstruction failed: {e}")


# --------------------------------------------------
# 11. DISPLAY RECONSTRUCTION RESULTS
# --------------------------------------------------

if "main_result" in st.session_state:

    result = st.session_state["main_result"]

    st.divider()
    st.header("3. Reconstruction Results")

    synthetic_count = int(
        result["synthetic"].sum()
    ) if "synthetic" in result.columns else 0

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric(
            "Total Rows",
            len(result)
        )

    with metric2:
        st.metric(
            "Reconstructed Rows",
            synthetic_count
        )

    with metric3:
        st.metric(
            "Selected Model",
            st.session_state["main_model"]
        )

    st.caption(
        f"Samples averaged: {st.session_state['main_samples']}"
    )

    st.subheader("Completed Cybersecurity Logs")

    st.dataframe(
        result.head(500),
        use_container_width=True,
        height=350
    )

    if "synthetic" in result.columns:
        st.info(
            "The synthetic column identifies rows where missing "
            "values were reconstructed."
        )

    output = result.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Reconstructed CSV",
        data=output,
        file_name="reconstructed_cyber_logs.csv",
        mime="text/csv",
        use_container_width=True
    )


# --------------------------------------------------
# 12. ARTIFICIAL MASKING EVALUATION
# --------------------------------------------------

st.divider()
st.header("4. Model Evaluation")

st.markdown(
    """
    Evaluate reconstruction quality using a **complete dataset**.

    This feature temporarily hides some known values, reconstructs
    them, and compares the predictions with the original values.
    """
)

st.warning(
    "Use a dataset with complete values in all required model "
    "columns. The sample_gaps.csv file is not suitable as ground "
    "truth if it already contains missing values."
)

eval_file = st.file_uploader(
    "Upload a complete CSV for evaluation",
    type=["csv"],
    key="evaluation_upload"
)

eval_col1, eval_col2 = st.columns(2)

with eval_col1:
    mask_percent = st.slider(
        "Percentage of rows to hide",
        min_value=5,
        max_value=20,
        value=10,
        step=5
    )

with eval_col2:
    eval_samples = st.slider(
        "Evaluation samples to average",
        min_value=1,
        max_value=5,
        value=3,
        key="evaluation_samples"
    )

evaluate_button = st.button(
    "Evaluate Model Performance",
    use_container_width=True
)


# --------------------------------------------------
# 13. EVALUATION PROCESS
# --------------------------------------------------

if evaluate_button:

    if eval_file is None:
        st.error("Please upload a complete evaluation dataset.")

    else:

        try:
            original_df = read_csv_bytes(
                eval_file.getvalue()
            )

            if len(original_df) > MAX_ROWS:
                st.error(
                    f"Evaluation is limited to {MAX_ROWS} rows."
                )
                st.stop()

            valid, message = check_dataset(
                original_df,
                required_columns
            )

            if not valid:
                st.error(message)
                st.stop()

            # Identify model features
            categorical_columns = [
                col for col in codec.cat_cols
                if col in original_df.columns
            ]

            numerical_columns = [
                col for col in codec.num_cols
                if col in original_df.columns
            ]

            evaluation_fields = (
                categorical_columns + numerical_columns
            )

            # Ensure the evaluation dataset is complete
            if original_df[evaluation_fields].isna().any().any():
                st.error(
                    "The evaluation dataset contains missing values "
                    "in model feature columns. Please upload a "
                    "complete dataset."
                )
                st.stop()

            # Select rows to hide
            number_to_hide = max(
                1,
                int(len(original_df) * mask_percent / 100)
            )

            rng = np.random.default_rng(42)

            hidden_indices = rng.choice(
                original_df.index.to_numpy(),
                size=number_to_hide,
                replace=False
            )

            # Create masked dataset
            masked_df = original_df.copy()

            masked_df.loc[
                hidden_indices,
                required_columns
            ] = np.nan

            st.info(
                f"{number_to_hide} rows selected for artificial masking."
            )

            # Prepare available models
            models_to_test = [
                ("Diffusion Model", None)
            ]

            if ref is not None:
                models_to_test.append(
                    ("Hybrid GAN + Diffusion Model", ref)
                )

            evaluation_summary = []
            detailed_results = []
            evaluation_outputs = []

            evaluation_progress = st.progress(
                0,
                text="Starting evaluation..."
            )

            # Test each model
            for model_index, (model_name, model_ref) in enumerate(
                models_to_test
            ):

                st.write(f"Evaluating: **{model_name}**")

                torch.manual_seed(42)
                np.random.seed(42)

                reconstructed = fill_gaps(
                    masked_df.copy(),
                    codec,
                    den,
                    model_ref,
                    eval_samples
                )

                # Categorical accuracy
                cat_accuracy = categorical_accuracy(
                    original_df,
                    reconstructed,
                    categorical_columns,
                    hidden_indices
                )

                # Numerical MAE and RMSE
                mae, rmse = numerical_metrics(
                    original_df,
                    reconstructed,
                    numerical_columns,
                    hidden_indices
                )

                evaluation_summary.append({
                    "Model": model_name,
                    "Categorical Accuracy": (
                        cat_accuracy
                        if cat_accuracy is not None
                        else np.nan
                    ),
                    "MAE": (
                        mae
                        if mae is not None
                        else np.nan
                    ),
                    "RMSE": (
                        rmse
                        if rmse is not None
                        else np.nan
                    )
                })

                # Detailed categorical results
                for col in categorical_columns:

                    actual = (
                        original_df.loc[hidden_indices, col]
                        .astype("string")
                        .str.strip()
                    )

                    predicted = (
                        reconstructed.loc[hidden_indices, col]
                        .astype("string")
                        .str.strip()
                    )

                    valid_values = (
                        actual.notna()
                        & predicted.notna()
                    )

                    if valid_values.sum() > 0:

                        accuracy = (
                            actual[valid_values]
                            == predicted[valid_values]
                        ).mean()

                        detailed_results.append({
                            "Model": model_name,
                            "Feature": col,
                            "Metric": "Categorical Accuracy",
                            "Value": float(accuracy)
                        })

                # Detailed numerical results
                for col in numerical_columns:

                    actual = pd.to_numeric(
                        original_df.loc[hidden_indices, col],
                        errors="coerce"
                    )

                    predicted = pd.to_numeric(
                        reconstructed.loc[hidden_indices, col],
                        errors="coerce"
                    )

                    valid_values = (
                        np.isfinite(actual)
                        & np.isfinite(predicted)
                    )

                    if valid_values.sum() > 0:

                        errors = (
                            actual[valid_values]
                            - predicted[valid_values]
                        )

                        detailed_results.append({
                            "Model": model_name,
                            "Feature": col,
                            "Metric": "MAE",
                            "Value": float(np.mean(np.abs(errors)))
                        })

                        detailed_results.append({
                            "Model": model_name,
                            "Feature": col,
                            "Metric": "RMSE",
                            "Value": float(
                                np.sqrt(np.mean(errors ** 2))
                            )
                        })

                # Save reconstructed output
                evaluation_outputs.append(
                    reconstructed.assign(
                        evaluation_model=model_name
                    )
                )

                evaluation_progress.progress(
                    (model_index + 1) / len(models_to_test),
                    text=f"Completed {model_name}"
                )

            # Store results
            summary_df = pd.DataFrame(evaluation_summary)

            details_df = pd.DataFrame(detailed_results)

            combined_output = pd.concat(
                evaluation_outputs,
                ignore_index=True
            )

            st.session_state["evaluation_summary"] = summary_df
            st.session_state["evaluation_details"] = details_df
            st.session_state["evaluation_output"] = combined_output

            st.success("Model evaluation completed!")

        except Exception as e:
            st.error(f"Evaluation failed: {e}")


# --------------------------------------------------
# 14. DISPLAY EVALUATION RESULTS
# --------------------------------------------------

if "evaluation_summary" in st.session_state:

    st.divider()
    st.subheader("Evaluation Summary")

    summary_df = st.session_state["evaluation_summary"]

    st.dataframe(
        summary_df,
        use_container_width=True
    )

    st.caption(
        "Higher categorical accuracy is better. Lower MAE and RMSE "
        "are better. Numerical errors are measured in each feature's "
        "original units."
    )

    st.subheader("Detailed Feature-Level Results")

    details_df = st.session_state["evaluation_details"]

    if not details_df.empty:
        st.dataframe(
            details_df,
            use_container_width=True
        )
    else:
        st.info("No detailed feature metrics were available.")

    st.subheader("Download Evaluation Results")

    evaluation_csv = (
        st.session_state["evaluation_output"]
        .to_csv(index=False)
        .encode("utf-8")
    )

    st.download_button(
        label="Download Evaluation CSV",
        data=evaluation_csv,
        file_name="cyber_log_evaluation_results.csv",
        mime="text/csv",
        use_container_width=True
    )


# --------------------------------------------------
# 15. FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#718096;">
        <p><b>Cyber Log Gap Filler</b></p>
        <p>Diffusion-Based Cybersecurity Log Reconstruction</p>
        <p>AI-generated reconstructions are estimates, not verified events.</p>
    </div>
    """,
    unsafe_allow_html=True
)
