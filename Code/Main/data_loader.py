from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

BEHAVIOR_CLASSES = [
    "sudden_acceleration",
    "sudden_right_turn",
    "sudden_left_turn",
    "sudden_break",
]


def _find_csv_files(folder_path: str) -> List[Path]:
    path = Path(folder_path)
    if not path.exists():
        return []
    if path.is_file() and path.suffix.lower() == ".csv":
        return [path]
    return sorted(path.rglob("*.csv"))


def _map_features_to_six_channels(df: pd.DataFrame) -> np.ndarray:
    """Maps numeric columns of one dataset into a 6-channel [Gyro_XYZ, Acc_XYZ] array."""
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    if numeric_df.empty:
        raise ValueError("No numeric columns found in CSV.")

    lower_map = {col.lower().strip(): col for col in numeric_df.columns}
    candidate_groups = [
        ["gyrox", "gyro_x", "gx", "roll_rate", "yaw_rate", "rpm"],
        ["gyroy", "gyro_y", "gy", "pitch_rate", "speed", "vehicle_speed"],
        ["gyroz", "gyro_z", "gz", "yaw", "heading", "throttle"],
        ["accx", "acc_x", "accel_x", "ax", "acceleration_x", "load"],
        ["accy", "acc_y", "accel_y", "ay", "acceleration_y", "maf"],
        ["accz", "acc_z", "accel_z", "az", "acceleration_z", "kpl"],
    ]

    numeric_cols = list(numeric_df.columns)
    channels: List[np.ndarray] = []

    for idx, candidates in enumerate(candidate_groups):
        matched_col = None
        for cand in candidates:
            if cand in lower_map:
                matched_col = lower_map[cand]
                break
        if matched_col is None:
            matched_col = numeric_cols[idx % len(numeric_cols)]
        col_vals = numeric_df[matched_col].to_numpy(dtype=np.float64)
        channels.append(col_vals)

    stacked = np.column_stack(channels)
    return np.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0)


def _extract_or_derive_labels(df: pd.DataFrame, features_6ch: np.ndarray) -> np.ndarray:
    """Uses an existing behavior/class column if present; otherwise derives 4 maneuver classes."""
    label_candidates = [
        c for c in df.columns
        if any(k in c.lower() for k in ["class", "label", "behavior", "behaviour", "event", "maneuver"])
    ]

    if label_candidates:
        raw_labels = df[label_candidates[0]].astype(str).str.strip().str.lower()
        mapping = {
            "sudden acceleration": "sudden_acceleration",
            "sudden_acceleration": "sudden_acceleration",
            "acceleration": "sudden_acceleration",
            "sudden right turn": "sudden_right_turn",
            "sudden_right_turn": "sudden_right_turn",
            "right turn": "sudden_right_turn",
            "sudden left turn": "sudden_left_turn",
            "sudden_left_turn": "sudden_left_turn",
            "left turn": "sudden_left_turn",
            "sudden break": "sudden_break",
            "sudden_brake": "sudden_break",
            "sudden_break": "sudden_break",
            "brake": "sudden_break",
            "braking": "sudden_break",
        }
        mapped = raw_labels.map(mapping)
        if mapped.notna().mean() > 0.5:
            return mapped.fillna("sudden_acceleration").to_numpy()

        encoder = LabelEncoder()
        encoded_idx = encoder.fit_transform(raw_labels) % len(BEHAVIOR_CLASSES)
        return np.array([BEHAVIOR_CLASSES[i] for i in encoded_idx])

    gx, gy, gz, ax, ay, az = [features_6ch[:, i] for i in range(6)]
    labels = []
    for i in range(len(features_6ch)):
        if ax[i] < -np.percentile(np.abs(ax), 65) or az[i] < -np.percentile(np.abs(az), 65):
            labels.append("sudden_break")
        elif ax[i] > np.percentile(np.abs(ax), 65):
            labels.append("sudden_acceleration")
        elif gz[i] > 0 or gy[i] > 0 or ay[i] > 0:
            labels.append("sudden_right_turn")
        else:
            labels.append("sudden_left_turn")
    return np.array(labels)


def load_single_dataset(
    dataset_dir: str,
    max_rows: int = 4000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Loads a single dataset folder/file independently without merging with other datasets."""
    csv_files = _find_csv_files(dataset_dir)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in path: {dataset_dir}")

    all_X: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    remaining = max_rows

    for csv_path in csv_files:
        if remaining <= 0:
            break
        df = pd.read_csv(csv_path, nrows=remaining, low_memory=False)
        if df.empty:
            continue
        x_part = _map_features_to_six_channels(df)
        y_part = _extract_or_derive_labels(df, x_part)
        all_X.append(x_part)
        all_y.append(y_part)
        remaining -= len(df)

    if not all_X:
        raise ValueError(f"No non-empty records loaded from: {dataset_dir}")

    X = np.vstack(all_X)
    y_str = np.concatenate(all_y)
    class_to_idx = {name: idx for idx, name in enumerate(BEHAVIOR_CLASSES)}
    y = np.array([class_to_idx[lbl] for lbl in y_str], dtype=np.int64)
    return X, y


def prepare_dataset_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, np.ndarray]:
    """Performs train-test split and fits StandardScaler strictly on that dataset's training split."""
    unique_classes, counts = np.unique(y, return_counts=True)
    can_stratify = len(unique_classes) > 1 and np.all(counts >= 2)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if can_stratify else None,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }