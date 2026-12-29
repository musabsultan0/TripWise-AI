from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from .config import FEATURES, TARGETS, CATEGORICAL, NUMERIC
from .data import load_dataset

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "tripwise_ann.keras"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"
METADATA_PATH = MODEL_DIR / "training_metadata.json"

def build_preprocessor():
    return ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("numeric", StandardScaler(), NUMERIC)
    ])

def build_ann(input_dim, output_dim=4):
    inputs = tf.keras.Input(shape=(input_dim,), name="trip_features")
    x = tf.keras.layers.Dense(128, activation="relu", name="hidden_128")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.20)(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="hidden_64")(x)
    x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.Dense(32, activation="relu", name="hidden_32")(x)
    outputs = tf.keras.layers.Dense(output_dim, activation="linear", name="expense_outputs")(x)
    model = tf.keras.Model(inputs, outputs, name="TripWise_MultiOutput_ANN")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse", metrics=["mae"])
    return model

def train_and_save(epochs=45):
    df = load_dataset()
    X = df[FEATURES]
    # Train on log costs to reduce the effect of high-cost long-haul trips.
    y = np.log1p(df[TARGETS].values.astype("float32"))
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pre = build_preprocessor()
    X_train_t = pre.fit_transform(X_train).astype("float32")
    X_test_t = pre.transform(X_test).astype("float32")
    model = build_ann(X_train_t.shape[1], len(TARGETS))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=.5, min_lr=1e-5)
    ]
    history = model.fit(X_train_t, y_train, validation_split=.15, epochs=epochs,
                        batch_size=64, verbose=0, callbacks=callbacks)
    pred = np.expm1(model.predict(X_test_t, verbose=0)).clip(0)
    actual = np.expm1(y_test).clip(0)
    total_actual = actual.sum(axis=1)
    total_pred = pred.sum(axis=1)
    metrics = {
        "total_cost_mae_inr": float(mean_absolute_error(total_actual, total_pred)),
        "total_cost_rmse_inr": float(np.sqrt(mean_squared_error(total_actual, total_pred))),
        "total_cost_r2": float(r2_score(total_actual, total_pred)),
        "component_mae_inr": {name: float(mean_absolute_error(actual[:,i], pred[:,i])) for i,name in enumerate(TARGETS)}
    }
    metadata = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "epochs_completed": int(len(history.history.get("loss", []))),
        "metrics": metrics,
        "data_mode": "Synthetic illustrative demo dataset",
        "disclaimer": "Metrics describe only the synthetic dataset and are not real market-price accuracy."
    }
    MODEL_DIR.mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    joblib.dump(pre, PREPROCESSOR_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model, pre, metadata

def load_artifacts():
    if MODEL_PATH.exists() and PREPROCESSOR_PATH.exists():
        model = tf.keras.models.load_model(MODEL_PATH)
        pre = joblib.load(PREPROCESSOR_PATH)
        meta = json.loads(METADATA_PATH.read_text()) if METADATA_PATH.exists() else {}
        return model, pre, meta
    return None, None, {}

def predict_costs(model, preprocessor, frame):
    X = preprocessor.transform(frame[FEATURES]).astype("float32")
    pred_log = model.predict(X, verbose=0)
    pred = np.expm1(pred_log).clip(0)
    result = pd.DataFrame(pred, columns=TARGETS, index=frame.index)
    result["total_cost_inr"] = result[TARGETS].sum(axis=1)
    return result
