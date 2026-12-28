
import re


# --------------------------------------------------
# 1. COLUMN NORMALIZATION
# --------------------------------------------------

def normalize_column_name(name):
    """Normalize column names for dataset identification."""

    name = str(name).strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)

    return name.strip("_")


def normalize_columns(columns):
    """Create a normalized representation of column names."""

    return {
        normalize_column_name(column): str(column).strip()
        for column in columns
    }


# --------------------------------------------------
# 2. DATASET PROFILES
# --------------------------------------------------

DATASET_PROFILES = {

    "Synthetic Cyber Logs": {
        "required": {
            "event_type",
            "protocol",
            "log_bytes",
            "log_dt"
        },
        "description": "Synthetic cybersecurity event logs"
    },

    "CICIDS2017": {
        "required": {
            "flow_duration",
            "total_fwd_packets",
            "total_backward_packets",
            "protocol"
        },
        "description": "Network traffic and intrusion detection dataset"
    },

    "UNSW-NB15": {
        "required": {
            "dur",
            "proto",
            "service",
            "state",
            "sbytes",
            "dbytes"
        },
        "description": "Network intrusion detection dataset"
    }

}


# --------------------------------------------------
# 3. DATASET DETECTION
# --------------------------------------------------

def detect_dataset(columns):

    normalized = set(
        normalize_columns(columns).keys()
    )

    matches = []

    for dataset_name, profile in DATASET_PROFILES.items():

        required = profile["required"]

        if required.issubset(normalized):

            matches.append({
                "name": dataset_name,
                "description": profile["description"],
                "detected": True
            })

    if matches:
        return matches[0]

    return {
        "name": "Unknown Dataset",
        "description": (
            "The uploaded CSV does not match a recognized "
            "dataset profile."
        ),
        "detected": False
    }


# --------------------------------------------------
# 4. DATASET PROFILE INFORMATION
# --------------------------------------------------

def get_supported_profiles():

    return {
        name: {
            "required_columns": sorted(profile["required"]),
            "description": profile["description"]
        }
        for name, profile in DATASET_PROFILES.items()
    }
