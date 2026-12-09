# ThreatTrace

A multilingual email and SMS spam detector you can use in your browser. Built with Scikit-learn and Streamlit, it classifies messages across English, Hindi, Nepali, and Chinese, highlights the exact words and structural signals behind every prediction, and lets you tune the detection threshold in real time.

Live demo: [spam-ham-email-detection-gc6raq5aawnmydwtwvn87l.streamlit.app](https://spam-ham-email-detection-gc6raq5aawnmydwtwvn87l.streamlit.app)

Streamlit Community Cloud puts the app to sleep when idle. Opening it after a quiet period can take 30 to 60 seconds to wake up.

## Features

- Real-time spam and phishing classification across four languages: English, Hindi, Nepali, and Chinese
- Automatic script detection covering Latin, Devanagari, and CJK characters, including mixed-script messages
- Three semantic risk tiers: Ham (Safe), Warning (Borderline Suspicious), and Spam / Phishing Detected
- Explainable predictions showing the top contributing keywords and structural flags (URLs, currency symbols, callback numbers, and numeric codes)
- Adjustable spam decision threshold slider (`20%` to `90%`) in the sidebar to tune sensitivity
- Built-in sample presets for both spam and legitimate messages in all four supported languages
- Live character counter and in-session prediction history table with zero external database setup required

## How it works

```text
User Message (EN / HI / NE / ZH)
       │
       ▼
Multilingual Normalization
(HTML unescape, Devanagari digits -> ASCII, URL/currency/phone masking)
       │
       ▼
FeatureUnion TF-IDF Vectorizer
├── Word N-grams (1, 2)
└── Character N-grams (2, 4)
       │
       ▼
Calibrated Linear SVM (CalibratedClassifierCV)
       │
       ▼
Spam & Ham Probabilities + Feature Weight Attribution
       │
       ▼
Streamlit Interface (Risk Banner, Trigger Chips, Session History)
```

1. **Preprocessing:** Raw text is lowercased, HTML entities are decoded, Devanagari numerals (`०-९`) are converted to standard digits (`0-9`), and high-signal patterns such as links, currency markers, and phone numbers are normalized into dedicated tokens (`urltoken`, `currencytoken`, `phonetoken`, `numtoken`).
2. **Feature extraction:** A `FeatureUnion` combines word-level `(1, 2)` n-grams with character-level `(2, 4)` n-grams so the model captures both vocabulary phrases and unspaced or morphologically varied text in Hindi, Nepali, and Chinese.
3. **Classification and explanation:** A `LinearSVC` model wrapped in `CalibratedClassifierCV` outputs calibrated probabilities (`Validation F1: 0.96`). For each prediction, `app.py` multiplies the active TF-IDF vector by the averaged classifier coefficients to surface the exact tokens pushing the message toward spam or ham.

## Tech stack

| Part | Technology |
| :--- | :--- |
| Machine Learning | Scikit-learn (`LinearSVC`, `CalibratedClassifierCV`, `TfidfVectorizer`, `FeatureUnion`) |
| Model Serialization | Joblib (`spam_detector_pipeline.joblib`) |
| Frontend & UI | Streamlit, custom CSS, `.streamlit/config.toml` |
| Data & Numerics | NumPy, Pandas |
| Hosting | Streamlit Community Cloud |

## Project structure

```text
spam-ham-email-detection/
├── .streamlit/
│   └── config.toml                 # High-contrast light theme configuration
├── data/                           # Training datasets
├── app.py                          # Streamlit web app, explainability logic, and UI
├── spam_detector.py                # Data cleaning, training, and evaluation script
├── spam_detector_pipeline.joblib   # Pre-trained Scikit-learn classification pipeline
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git exclusion rules
└── README.md                       # Project documentation
```

## Getting started

### Prerequisites

- Python 3.10 or newer

### 1. Clone the repository

```bash
git clone [https://github.com/safal010/spam-ham-email-detection.git](https://github.com/safal010/spam-ham-email-detection.git)
cd spam-ham-email-detection
```

### 2. Create and activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

On macOS or Linux, activate with `source venv/bin/activate` instead.

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Retrain the model

The repository already includes `spam_detector_pipeline.joblib`. If you update the datasets inside `data/`, regenerate the model file with:

```bash
python spam_detector.py
```

### 5. Run the application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser, select a sample preset or paste a message, and click **Analyze Message**.

## Deployment

This app runs as a standalone application on **Streamlit Community Cloud** with no external database or secret keys required:

1. Push `app.py`, `requirements.txt`, `spam_detector_pipeline.joblib`, and `.streamlit/config.toml` to GitHub.
2. Sign in to [share.streamlit.io](https://share.streamlit.io) and select `safal010/spam-ham-email-detection`.
3. Set the main file path to `app.py` and click **Deploy**.

## Customizing the app

- **Sample presets:** Edit the `SAMPLE_MESSAGES` dictionary in `app.py` to add or modify test messages.
- **Warning band width:** Adjust `warn_floor = max(10, spam_threshold - 15)` in `app.py` to widen or narrow the amber borderline review zone.
- **Theme colors:** Update `.streamlit/config.toml` and the CSS variables in `app.py` to customize background, text, or semantic status colors.

## Limitations

- Session history is stored in `st.session_state` in memory; refreshing or closing the browser tab clears the history table.
- Predictions reflect patterns learned from the training corpora and may misclassify heavily obfuscated text or unfamiliar regional slang.
- Character and word feature attribution highlights linear model weights rather than deep contextual reasoning.