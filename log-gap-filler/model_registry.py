
from pathlib import Path
from functools import lru_cache

from imputer import load_model

BASE_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=10)
def load_registered_model(model_path):
    return load_model(model_path)


def discover_models():
    """Find all available trained model checkpoints."""

    model_files = sorted(BASE_DIR.glob("model*.pt"))
    models = []

    for path in model_files:
        try:
            codec, den, ref = load_registered_model(str(path))

            models.append({
                "name": path.stem,
                "path": str(path),
                "columns": codec.required_columns(),
                "codec": codec,
                "den": den,
                "ref": ref,
                "has_refiner": ref is not None
            })

        except Exception as error:
            print(f"Could not load {path.name}: {error}")

    return models


def find_compatible_models(columns):
    """Find checkpoints whose required columns exist in the CSV."""

    uploaded_columns = {
        str(column).strip().lower()
        for column in columns
    }

    compatible = []

    for model in discover_models():
        required = {
            str(column).strip().lower()
            for column in model["columns"]
        }

        if required.issubset(uploaded_columns):
            compatible.append(model)

    return compatible
