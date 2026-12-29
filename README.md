# TripWise AI
## Intelligent Travel Cost Prediction & Budget Planning System

TripWise AI is an end-to-end Deep Learning portfolio prototype. It uses a multi-output Artificial Neural Network (ANN) built with TensorFlow/Keras and a polished Streamlit interface to estimate trip expense components from travel preferences.

### Main features
- Interactive trip planner
- ANN-based estimates for transport, accommodation, food and activities
- Total trip budget and per-traveller estimate
- Expense breakdown visualizations
- Destination cost analytics over the bundled demo dataset
- Batch CSV prediction and downloadable results
- Model Lab with training metadata and regression metrics
- Project guide and architecture documentation

> **Data transparency:** The included 5,000-row dataset is synthetic and generated from illustrative formulas. It is provided so the project runs immediately and demonstrates the full ANN workflow. It does not represent current travel prices, live fares or hotel quotes. Metrics only describe performance on synthetic data. Do not claim real-world price accuracy from this demo.

## Architecture

```mermaid
flowchart TD
 A[Trip preferences] --> B[Input validation]
 B --> C[OneHotEncoder + StandardScaler]
 C --> D[ANN shared layers: 128 → 64 → 32]
 D --> E[4-output expense regression head]
 E --> F[Transport / Hotel / Food / Activities]
 F --> G[Sum expense components]
 G --> H[Streamlit trip planner]
 H --> I[Budget dashboard and CSV export]
```

## Tech stack
Python, Pandas, NumPy, Scikit-learn, TensorFlow/Keras, Plotly, Streamlit, Joblib.

## Quick start — Windows
Python 3.10 or 3.11 is recommended for TensorFlow compatibility.

```powershell
cd TripWise_AI
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.train
streamlit run app.py
```

Open the URL printed by Streamlit, usually `http://localhost:8501`.

The application automatically trains a demo model on first launch if model files are missing. Training explicitly can take a few minutes depending on your computer.

## macOS / Linux

```bash
cd TripWise_AI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.train
streamlit run app.py
```

## Folder structure

```text
TripWise_AI/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── tripwise_demo_dataset.csv
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   └── train.py
├── models/
│   └── README.md
├── architecture/
│   └── system_architecture.mmd
└── docs/
    ├── PROJECT_SUMMARY.md
    ├── DATASET_GUIDE.md
    └── RESUME_LINKEDIN.md
```

## ANN architecture
- Input features: origin, destination, distance, duration, travellers, season, transport, hotel, meal, activity style and booking lead time.
- Preprocessing: OneHotEncoder for categorical features and StandardScaler for numerical features.
- Shared ANN: Dense(128, ReLU) → BatchNormalization → Dropout(0.20) → Dense(64, ReLU) → Dropout(0.15) → Dense(32, ReLU).
- Output: four linear neurons for transport, accommodation, food and activity expense estimates.
- Loss: Mean Squared Error (MSE); optimizer: Adam.
- Predictions are inverse-transformed from log1p target scale to INR.

## Dataset
`data/tripwise_demo_dataset.csv` contains 5,000 generated demo trips. Inputs cover departure city, destination, approximate distance, trip duration, travellers, season, transport mode, hotel category, meal plan, activity level and booking lead time. Targets are synthetic expense components.

See `docs/DATASET_GUIDE.md` for the formula assumptions and a roadmap for replacing the demo dataset with dated, sourced travel-price observations.

## Portfolio roadmap
1. Run the starter project and understand the pipeline.
2. Replace synthetic records with a sourced, licensed, dated travel-price dataset.
3. Add route and seasonality features supported by the data.
4. Compare ANN against Linear Regression, Random Forest and Gradient Boosting.
5. Evaluate using a chronological holdout to reduce temporal leakage.
6. Add model interpretation and uncertainty ranges.
7. Deploy to Streamlit Community Cloud and add screenshots.
8. Publish the GitHub repository and document the data limitations.

## Responsible use
TripWise AI is an educational cost-estimation prototype. It does not access live travel providers, make bookings or guarantee prices. Use current provider quotes for actual travel decisions.


