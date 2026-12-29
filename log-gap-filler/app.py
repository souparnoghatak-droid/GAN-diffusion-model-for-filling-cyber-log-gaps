
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from imputer import fill_gaps
from model_registry import discover_models, find_compatible_models
from dataset_adapter import detect_dataset


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Cyber Log Gap Filler",
    page_icon="🔐",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# File-size safeguard, not a row-count restriction.
MAX_UPLOAD_MB = 100

# Evaluation is computationally expensive because it
# reconstructs masked windows repeatedly.
MAX_EVALUATION_ROWS = 5000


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
# 3. AUTOMATIC MODEL DISCOVERY
# --------------------------------------------------

@st.cache_resource
def get_models():
    return discover_models()


try:
    available_models = get_models()

    if not available_models:
        st.error(
            "No trained model checkpoints were found. "
            "Please add a valid model*.pt file to the project folder."
        )
        st.stop()

except Exception as e:
    st.error(f"Could not discover trained models: {e}")
    st.stop()


# --------------------------------------------------
# 4. HELPER FUNCTIONS
# --------------------------------------------------

def read_csv_bytes(data):
    """
    Read the complete CSV file.

    No fixed row limit is applied. File-size protection
    is handled separately before reading the upload.
    """

    if not data:
        raise ValueError("The uploaded CSV file is empty.")

    df = pd.read_csv(
        io.BytesIO(data),
        skip_blank_lines=False,
        low_memory=False
    )

    if df.empty:
        raise ValueError(
            "The CSV contains no data rows."
        )

    df.columns = (
        df.columns.astype(str).str.strip()
    )

    if df.columns.duplicated().any():
        duplicates = (
            df.columns[df.columns.duplicated()]
            .tolist()
        )

        raise ValueError(
            f"Duplicate column names found: {duplicates}"
        )

    return df


def check_upload_size(file_size):
    """Check uploaded file size in bytes."""

    size_mb = file_size / (1024 * 1024)

    if size_mb > MAX_UPLOAD_MB:
        return (
            False,
            f"File size is {size_mb:.2f} MB. "
            f"The current application limit is "
            f"{MAX_UPLOAD_MB} MB."
        )

    return True, ""


def check_dataset(df, required_columns):
    """Validate the uploaded dataset against a model schema."""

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

    return True, ""


def categorical_accuracy(
    original,
    reconstructed,
    columns,
    indices
):
    """Calculate categorical accuracy on hidden rows."""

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

        scores.append(
            float(
                (actual[valid] == predicted[valid]).mean()
            )
        )

    if not scores:
        return None

    return float(np.mean(scores))


def numerical_metrics(
    original,
    reconstructed,
    columns,
    indices
):
    """Calculate numerical MAE and RMSE."""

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

        valid = np.isfinite(actual) & np.isfinite(predicted)

        if valid.sum() == 0:
            continue

        actual_values.extend(
            actual[valid].tolist()
        )

        predicted_values.extend(
            predicted[valid].tolist()
        )

    if not actual_values:
        return None, None

    actual_array = np.array(
        actual_values,
        dtype=float
    )

    predicted_array = np.array(
        predicted_values,
        dtype=float
    )

    errors = actual_array - predicted_array

    mae = float(
        np.mean(np.abs(errors))
    )

    rmse = float(
        np.sqrt(np.mean(errors ** 2))
    )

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
# 6. INPUT DATASET
# --------------------------------------------------

st.header("1. Upload Cybersecurity Logs")

uploaded = st.file_uploader(
    "Choose your CSV file",
    type=["csv"],
    key="main_upload",
    help=(
        "Upload a cybersecurity log CSV file. "
        "The application reads all rows, subject to its file-size limit."
    )
)

use_sample = st.checkbox(
    "Use sample dataset instead"
)

df = None


if uploaded is not None:

    st.write(
        "File selected:",
        uploaded.name
    )

    file_size_mb = (
        uploaded.size / (1024 * 1024)
    )

    st.write(
        "File size:",
        f"{file_size_mb:.2f} MB"
    )

    size_valid, size_message = check_upload_size(
        uploaded.size
    )

    if not size_valid:

        st.error(size_message)

    else:

        try:

            df = read_csv_bytes(
                uploaded.getvalue()
            )

            st.success(
                "CSV uploaded and read successfully!"
            )

            st.caption(
                "The complete CSV has been loaded. "
                "No row-count truncation was applied."
            )

        except Exception as e:

            st.error(
                f"File reading failed: {e}"
            )


elif use_sample:

    sample_path = BASE_DIR / "sample_gaps.csv"

    if sample_path.exists():

        try:

            df = read_csv_bytes(
                sample_path.read_bytes()
            )

            st.success(
                "Sample dataset loaded successfully!"
            )

        except Exception as e:

            st.error(
                f"Sample loading failed: {e}"
            )

    else:

        st.error(
            "sample_gaps.csv not found."
        )


# --------------------------------------------------
# 7. DATASET PREVIEW
# --------------------------------------------------

if df is not None:

    st.subheader("Dataset Preview")

    st.write(
        f"Rows: {len(df):,} | "
        f"Columns: {len(df.columns)}"
    )

    st.dataframe(
        df.head(200),
        use_container_width=True,
        height=300
    )


# --------------------------------------------------
# 8. AUTOMATIC DATASET DETECTION
# --------------------------------------------------

st.subheader("Dataset Identification")

if df is not None:

    dataset_info = detect_dataset(
        df.columns
    )

    if dataset_info["detected"]:

        st.success(
            f"Detected Dataset: {dataset_info['name']}"
        )

        st.caption(
            dataset_info["description"]
        )

    else:

        st.warning(
            "Unknown dataset format. "
            "A custom dataset adapter may be required."
        )

        st.caption(
            dataset_info["description"]
        )

else:

    st.info(
        "Upload a CSV file to identify its dataset format."
    )


st.divider()


# --------------------------------------------------
# 9. MODEL COMPATIBILITY
# --------------------------------------------------

st.header("2. Model Detection")

if df is not None:

    compatible_models = find_compatible_models(
        df.columns
    )

else:

    compatible_models = available_models


if not compatible_models:

    st.error(
        "No compatible trained model was found for this dataset."
    )

    st.info(
        "The uploaded dataset may require a different "
        "preprocessing adapter and a separately trained model."
    )

    st.stop()


model_names = [
    model["name"]
    for model in compatible_models
]


selected_model_name = st.selectbox(
    "Select Trained Model",
    model_names,
    key="registered_model_selection"
)


selected_entry = next(
    model for model in compatible_models
    if model["name"] == selected_model_name
)


codec = selected_entry["codec"]
den = selected_entry["den"]
ref = selected_entry["ref"]

required_columns = codec.required_columns()


st.success(
    f"Compatible model detected: {selected_model_name}"
)

st.write(
    "Required dataset columns:"
)

st.code(
    ", ".join(required_columns)
)


if ref is None:

    st.info(
        "This checkpoint contains a Diffusion model only. "
        "Train a Hybrid GAN + Diffusion checkpoint to enable "
        "the hybrid architecture."
    )


# --------------------------------------------------
# 10. DATASET VALIDATION
# --------------------------------------------------

dataset_valid = False

if df is not None:

    dataset_valid, validation_message = check_dataset(
        df,
        required_columns
    )

    if not dataset_valid:

        st.error(
            validation_message
        )

    else:

        st.success(
            "Dataset columns are compatible with the selected model."
        )


# --------------------------------------------------
# 11. RECONSTRUCTION SETTINGS
# --------------------------------------------------

st.divider()

st.header("3. Reconstruction Settings")


model_options = [
    "Diffusion Model"
]

if ref is not None:

    model_options.append(
        "Hybrid GAN + Diffusion Model"
    )


selected_architecture = st.selectbox(
    "Select Model Architecture",
    model_options
)


samples = st.slider(
    "Samples to Average",
    min_value=1,
    max_value=5,
    value=3,
    help=(
        "Number of sampling runs to average. "
        "Higher values take longer to process."
    )
)


st.caption(
    "Samples to Average controls repeated sampling. "
    "It does not select the number of different models."
)

st.caption(
    f"Selected checkpoint: {selected_model_name}"
)


run_reconstruction = st.button(
    "Fill Missing Log Values",
    use_container_width=True,
    disabled=(
        df is None or not dataset_valid
    )
)


# --------------------------------------------------
# 12. RUN RECONSTRUCTION
# --------------------------------------------------

if run_reconstruction:

    selected_ref = (
        ref
        if selected_architecture
        == "Hybrid GAN + Diffusion Model"
        else None
    )

    try:

        progress_bar = st.progress(
            0,
            text="Preparing dataset..."
        )

        torch.manual_seed(0)

        result = fill_gaps(
            df.copy(),
            codec,
            den,
            selected_ref,
            samples,
            progress=lambda p: progress_bar.progress(
                min(int(p * 100), 100),
                text="Generating missing log values..."
            )
        )

        progress_bar.progress(
            100,
            text="Reconstruction completed!"
        )

        st.session_state["main_result"] = result

        st.session_state["main_model"] = (
            selected_model_name
        )

        st.session_state["main_architecture"] = (
            selected_architecture
        )

        st.session_state["main_samples"] = samples

        st.session_state["main_input_name"] = (
            uploaded.name
            if uploaded is not None
            else "Sample dataset"
        )

        st.success(
            "Log reconstruction completed successfully!"
        )

    except Exception as e:

        st.error(
            f"Reconstruction failed: {e}"
        )


# --------------------------------------------------
# 13. DISPLAY RECONSTRUCTION RESULTS
# --------------------------------------------------

if "main_result" in st.session_state:

    result = st.session_state["main_result"]

    st.divider()

    st.header(
        "4. Reconstruction Results"
    )

    synthetic_count = (
        int(result["synthetic"].sum())
        if "synthetic" in result.columns
        else 0
    )

    metric1, metric2, metric3 = st.columns(3)

    with metric1:

        st.metric(
            "Total Rows",
            f"{len(result):,}"
        )

    with metric2:

        st.metric(
            "Reconstructed Rows",
            f"{synthetic_count:,}"
        )

    with metric3:

        st.metric(
            "Selected Model",
            st.session_state["main_architecture"]
        )

    st.caption(
        f"Checkpoint: {st.session_state['main_model']}"
    )

    st.caption(
        f"Samples averaged: {st.session_state['main_samples']}"
    )

    st.subheader(
        "Completed Cybersecurity Logs"
    )

    st.dataframe(
        result.head(500),
        use_container_width=True,
        height=350
    )

    if "synthetic" in result.columns:

        st.info(
            "The synthetic column identifies rows where "
            "missing values were reconstructed."
        )

    output = result.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Reconstructed CSV",
        data=output,
        file_name="reconstructed_cyber_logs.csv",
        mime="text/csv",
        use_container_width=True
    )


# --------------------------------------------------
# 14. ARTIFICIAL MASKING EVALUATION
# --------------------------------------------------

st.divider()

st.header(
    "5. Model Evaluation"
)

st.markdown(
    """
    Evaluate reconstruction quality using a complete dataset.

    This feature temporarily hides known values, reconstructs
    them, and compares the predictions with the original values.
    """
)

st.warning(
    "Use a dataset with complete values in all required model "
    "columns. A dataset that already contains missing values "
    "cannot be used as complete ground truth."
)

st.info(
    f"Evaluation is limited to {MAX_EVALUATION_ROWS:,} rows "
    "per run to control computation time. "
    "This does not restrict the main reconstruction feature."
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
    use_container_width=True,
    disabled=(eval_file is None)
)


# --------------------------------------------------
# 15. EVALUATION PROCESS
# --------------------------------------------------

if evaluate_button:

    try:

        eval_size_valid, eval_size_message = (
            check_upload_size(eval_file.size)
        )

        if not eval_size_valid:

            st.error(
                eval_size_message
            )

            st.stop()


        original_df = read_csv_bytes(
            eval_file.getvalue()
        )


        if len(original_df) > MAX_EVALUATION_ROWS:

            st.error(
                f"Evaluation dataset has {len(original_df):,} rows. "
                f"The evaluation limit is "
                f"{MAX_EVALUATION_ROWS:,} rows. "
                "You can still use the main reconstruction feature "
                "for larger datasets."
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
            categorical_columns
            + numerical_columns
        )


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
            int(
                len(original_df)
                * mask_percent / 100
            )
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
            f"{number_to_hide:,} rows selected for artificial masking."
        )


        # Prepare architectures

        models_to_test = [
            ("Diffusion Model", None)
        ]


        if ref is not None:

            models_to_test.append(
                (
                    "Hybrid GAN + Diffusion Model",
                    ref
                )
            )


        evaluation_summary = []

        detailed_results = []

        evaluation_outputs = []


        evaluation_progress = st.progress(
            0,
            text="Starting evaluation..."
        )


        # Test architectures

        for model_index, (model_name, model_ref) in enumerate(
            models_to_test
        ):

            st.write(
                f"Evaluating: **{model_name}**"
            )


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


            # Numerical metrics

            mae, rmse = numerical_metrics(
                original_df,
                reconstructed,
                numerical_columns,
                hidden_indices
            )


            evaluation_summary.append({

                "Checkpoint": selected_model_name,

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

                        "Checkpoint": selected_model_name,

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

                        "Checkpoint": selected_model_name,

                        "Model": model_name,

                        "Feature": col,

                        "Metric": "MAE",

                        "Value": float(
                            np.mean(np.abs(errors))
                        )

                    })

                    detailed_results.append({

                        "Checkpoint": selected_model_name,

                        "Model": model_name,

                        "Feature": col,

                        "Metric": "RMSE",

                        "Value": float(
                            np.sqrt(
                                np.mean(errors ** 2)
                            )
                        )

                    })


            # Save reconstructed output

            evaluation_outputs.append(
                reconstructed.assign(
                    evaluation_model=model_name,
                    evaluation_checkpoint=selected_model_name
                )
            )


            evaluation_progress.progress(
                (model_index + 1) / len(models_to_test),
                text=f"Completed {model_name}"
            )


        # Store results

        summary_df = pd.DataFrame(
            evaluation_summary
        )

        details_df = pd.DataFrame(
            detailed_results
        )

        combined_output = pd.concat(
            evaluation_outputs,
            ignore_index=True
        )


        st.session_state["evaluation_summary"] = (
            summary_df
        )

        st.session_state["evaluation_details"] = (
            details_df
        )

        st.session_state["evaluation_output"] = (
            combined_output
        )


        st.success(
            "Model evaluation completed!"
        )


    except Exception as e:

        st.error(
            f"Evaluation failed: {e}"
        )


# --------------------------------------------------
# 16. DISPLAY EVALUATION RESULTS
# --------------------------------------------------

if "evaluation_summary" in st.session_state:

    st.divider()

    st.subheader(
        "Evaluation Summary"
    )

    summary_df = (
        st.session_state["evaluation_summary"]
    )

    st.dataframe(
        summary_df,
        use_container_width=True
    )

    st.caption(
        "Higher categorical accuracy is better. "
        "Lower MAE and RMSE are better. "
        "Numerical errors are measured in each feature's "
        "original units."
    )

    st.subheader(
        "Detailed Feature-Level Results"
    )

    details_df = (
        st.session_state["evaluation_details"]
    )

    if not details_df.empty:

        st.dataframe(
            details_df,
            use_container_width=True
        )

    else:

        st.info(
            "No detailed feature metrics were available."
        )

    st.subheader(
        "Download Evaluation Results"
    )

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
# 17. FOOTER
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
