from datetime import datetime
import html
import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ==========================================
# Page Configuration & Custom CSS
# ==========================================
st.set_page_config(
    page_title="ShieldAI - Multilingual Spam Detector",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
        max-width: 1180px;
    }
    .hero-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 1.4rem 1.75rem;
        margin-bottom: 1.4rem;
        color: #f8fafc;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0;
    }
    .lang-pill {
        display: inline-block;
        background: rgba(56, 189, 248, 0.14);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-top: 0.65rem;
    }
    .verdict-spam {
        background: linear-gradient(135deg, rgba(220, 38, 38, 0.18), rgba(153, 27, 27, 0.12));
        border: 1px solid rgba(248, 113, 113, 0.45);
        border-left: 6px solid #ef4444;
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
    }
    .verdict-ham {
        background: linear-gradient(135deg, rgba(22, 163, 74, 0.18), rgba(21, 128, 61, 0.12));
        border: 1px solid rgba(74, 222, 128, 0.45);
        border-left: 6px solid #22c55e;
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
    }
    .verdict-title {
        font-size: 1.3rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .verdict-sub {
        font-size: 0.9rem;
        opacity: 0.9;
        margin: 0;
    }
    .chip-spam {
        display: inline-block;
        background: rgba(239, 68, 68, 0.16);
        color: #fca5a5;
        border: 1px solid rgba(239, 68, 68, 0.4);
        border-radius: 6px;
        padding: 0.15rem 0.55rem;
        font-family: monospace;
        font-size: 0.85rem;
        margin: 0.2rem 0.3rem 0.2rem 0;
    }
    .chip-ham {
        display: inline-block;
        background: rgba(34, 197, 94, 0.16);
        color: #86efac;
        border: 1px solid rgba(34, 197, 94, 0.4);
        border-radius: 6px;
        padding: 0.15rem 0.55rem;
        font-family: monospace;
        font-size: 0.85rem;
        margin: 0.2rem 0.3rem 0.2rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# Load ML Model
# ==========================================
@st.cache_resource
def load_model_and_weights():
    model = joblib.load("spam_detector_pipeline.joblib")
    vectorizer = model.named_steps["features"]
    clf = model.named_steps["clf"]
    weights = np.mean([c.estimator.coef_[0] for c in clf.calibrated_classifiers_], axis=0)
    feature_names = vectorizer.get_feature_names_out()
    return model, vectorizer, feature_names, weights


if not os.path.exists("spam_detector_pipeline.joblib"):
    st.error("Could not find 'spam_detector_pipeline.joblib'. Run 'python spam_detector.py' first.")
    st.stop()

pipeline, vectorizer, feature_names, feature_weights = load_model_and_weights()

# ==========================================
# Session State Initialization
# ==========================================
if "message_input" not in st.session_state:
    st.session_state.message_input = ""
if "session_logs" not in st.session_state:
    st.session_state.session_logs = []

# ==========================================
# Preprocessing, Script Detection & Explainability
# ==========================================
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

SPECIAL_TOKEN_DESCRIPTIONS = {
    "urltoken": "Contains a **web link / URL** (frequently used in phishing redirects)",
    "currencytoken": "Mentions **money or currency symbols** (`$`, `£`, `₹`, `रु`, `¥`)",
    "phonetoken": "Includes a **phone number or 5+ digit shortcode** (callback / SMS scam signal)",
    "numtoken": "Contains **numeric figures or reference codes** (amounts, dates, or IDs)",
}


def clean_multilingual(text):
    text = html.unescape(str(text)).lower()
    text = text.translate(DEVANAGARI_DIGITS)
    text = re.sub(r"(http\S+|www\.\S+)", " urltoken ", text)
    text = re.sub(r"[£$€₹¥]|(?:rs|npr|rmb|रु)\.?(?=\s*\d)", " currencytoken ", text)
    text = re.sub(r"\b\d{5,}\b", " phonetoken ", text)
    text = re.sub(r"\b\d+p\b", " currencytoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    text = re.sub(r"[^a-z\u0900-\u097f\u4e00-\u9fff\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def detect_script(text):
    scripts = []
    if re.search(r"[a-zA-Z]", text):
        scripts.append("English / Romanized")
    if re.search(r"[\u0900-\u097f]", text):
        scripts.append("Devanagari (HI / NE)")
    if re.search(r"[\u4e00-\u9fff]", text):
        scripts.append("Chinese (中文)")
    return " + ".join(scripts) if scripts else "Numeric / Symbols"


def explain_prediction(cleaned_text, pred_label):
    vec = vectorizer.transform([cleaned_text]).toarray()[0]
    contributions = vec * feature_weights

    detected_signals = []
    keyword_impacts = []

    for idx in np.where(vec > 0)[0]:
        raw_name = feature_names[idx]
        score = contributions[idx]

        if not raw_name.startswith("word_tfidf__"):
            continue

        token = raw_name.replace("word_tfidf__", "")
        parts = token.split()

        if len(parts) == 1 and parts[0] in SPECIAL_TOKEN_DESCRIPTIONS:
            if (pred_label == 1 and score > 0) or (pred_label == 0 and score < 0):
                detected_signals.append((abs(score), SPECIAL_TOKEN_DESCRIPTIONS[parts[0]]))
        elif not any(p in SPECIAL_TOKEN_DESCRIPTIONS for p in parts):
            if pred_label == 1 and score > 0:
                keyword_impacts.append((score, token))
            elif pred_label == 0 and score < 0:
                keyword_impacts.append((abs(score), token))

    detected_signals.sort(reverse=True)
    keyword_impacts.sort(reverse=True)
    return [d for _, d in detected_signals[:3]], [w for _, w in keyword_impacts[:6]]


# ==========================================
# Sample Presets
# ==========================================
SAMPLE_MESSAGES = {
    "Select a sample preset...": "",
    "English - Billing Phishing (Spam)": (
        "Your annual subscription for CloudSuite Enterprise ($489.00) will automatically renew tomorrow morning. "
        "If you did not authorize this renewal or wish to cancel before the charge processes, please reach out "
        "to our billing desk at +1 (800) 555-0199 between 8:00 AM and 6:00 PM EST."
    ),
    "English - Colleague Check-in (Ham)": (
        "Hey, can you call me when you're free? I left the updated project notes in your email before lunch."
    ),
    "Hindi - Prize Scam (Spam)": (
        "बधाई हो! आपने ₹25,000 जीते हैं। अभी क्लेम करने के लिए http://win-cash.in पर क्लिक करें।"
    ),
    "Hindi - Office Meeting (Ham)": (
        "कल की मीटिंग के नोट्स मैंने तुम्हारे ईमेल पर भेज दिए हैं, कृपया देख लेना।"
    ),
    "Nepali - Lottery Scam (Spam)": (
        "बधाई छ! तपाईंले रु ५०,००० को चिठ्ठा जित्नुभएको छ। पुरस्कार दाबी गर्न 9801122334 मा फोन गर्नुहोस्।"
    ),
    "Nepali - Evening Meetup (Ham)": (
        "दाइ आज बेलुका कति बजे भेट्ने हो? कीर्तिपुर चोकमा बसौं है।"
    ),
    "Chinese - Jackpot Link (Spam)": (
        "恭喜您获得¥10,000大奖，请点击 www.lucky-draw.cn 立即领取！"
    ),
    "Chinese - Project Update (Ham)": (
        "你好，明天的项目报告我已经发到你邮箱了，请查收。"
    ),
}

# ==========================================
# Sidebar
# ==========================================
with st.sidebar:
    st.header("Detection Settings")
    spam_threshold = st.slider(
        "Spam Decision Threshold (%)",
        min_value=20,
        max_value=90,
        value=50,
        step=5,
        help="Messages with a spam probability above this cutoff are flagged as SPAM."
    )
    st.caption(f"Current cutoff: **{spam_threshold}%** probability")

    st.divider()
    st.subheader("Session Summary")
    total_count = len(st.session_state.session_logs)
    spam_count = sum(1 for row in st.session_state.session_logs if row["Verdict"] == "SPAM")
    ham_count = total_count - spam_count

    s1, s2, s3 = st.columns(3)
    s1.metric("Total", total_count)
    s2.metric("Spam", spam_count)
    s3.metric("Ham", ham_count)

    if total_count > 0:
        if st.button("Clear Session History", use_container_width=True):
            st.session_state.session_logs = []
            st.rerun()

    st.divider()
    st.subheader("Model Architecture")
    st.markdown("""
    - **Features:** Word `(1,2)` + Char `(2,4)` TF-IDF
    - **Classifier:** Calibrated Linear SVM
    - **Validation F1:** `0.96`
    """)

# ==========================================
# Hero Header
# ==========================================
st.markdown("""
<div class="hero-card">
    <div class="hero-title">ShieldAI - Multilingual Spam & Phishing Detector</div>
    <p class="hero-subtitle">Real-time NLP classification with explainable feature attribution.</p>
    <div>
        <span class="lang-pill">English</span>
        <span class="lang-pill">हिन्दी (Hindi)</span>
        <span class="lang-pill">नेपाली (Nepali)</span>
        <span class="lang-pill">中文 (Chinese)</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# Main Two-Column Workspace
# ==========================================
left_col, right_col = st.columns([1.15, 1], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader("Message Input")

        selected_preset = st.selectbox(
            "Load a test example:",
            options=list(SAMPLE_MESSAGES.keys()),
            label_visibility="collapsed"
        )
        if selected_preset != "Select a sample preset...":
            st.session_state.message_input = SAMPLE_MESSAGES[selected_preset]

        user_text = st.text_area(
            "Paste email or SMS content:",
            value=st.session_state.message_input,
            height=210,
            placeholder="Paste any email or SMS in English, Hindi, Nepali, or Chinese...",
            label_visibility="collapsed"
        )

        char_count = len(user_text.strip())
        script_label = detect_script(user_text) if char_count > 0 else "Waiting for text..."
        st.caption(f"**Characters:** `{char_count}` &nbsp;|&nbsp; **Detected Script:** `{script_label}`")

        btn_col1, btn_col2 = st.columns([3, 1])
        with btn_col1:
            analyze_clicked = st.button("Analyze Message", type="primary", use_container_width=True)
        with btn_col2:
            if st.button("Clear", use_container_width=True):
                st.session_state.message_input = ""
                st.rerun()

with right_col:
    with st.container(border=True):
        st.subheader("Analysis & Explanation")

        if analyze_clicked:
            if not user_text.strip():
                st.warning("Please paste a message or pick a sample preset first.")
            else:
                cleaned = clean_multilingual(user_text)
                probs = pipeline.predict_proba([cleaned])[0]
                ham_prob = probs[0] * 100
                spam_prob = probs[1] * 100

                pred = 1 if spam_prob >= spam_threshold else 0
                verdict_str = "SPAM" if pred == 1 else "HAM"

                if pred == 1:
                    st.markdown(f"""
                    <div class="verdict-spam">
                        <div class="verdict-title">SPAM / PHISHING DETECTED</div>
                        <p class="verdict-sub">Spam risk is <b>{spam_prob:.1f}%</b> (exceeds your {spam_threshold}% threshold).</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="verdict-ham">
                        <div class="verdict-title">HAM - LEGITIMATE MESSAGE</div>
                        <p class="verdict-sub">Legitimate confidence is <b>{ham_prob:.1f}%</b> (below your {spam_threshold}% spam threshold).</p>
                    </div>
                    """, unsafe_allow_html=True)

                m1, m2, m3 = st.columns(3)
                m1.metric("Spam Risk", f"{spam_prob:.1f}%")
                m2.metric("Ham Confidence", f"{ham_prob:.1f}%")
                m3.metric("Verdict", verdict_str)

                st.progress(int(round(spam_prob)))

                top_signals, top_words = explain_prediction(cleaned, pred)
                st.markdown("#### Why this classification?")

                if pred == 1:
                    st.write("This message contains patterns strongly associated with unsolicited or fraudulent messages:")
                    for signal in top_signals:
                        st.markdown(f"- {signal}")
                    if top_words:
                        chips = "".join(f'<span class="chip-spam">{html.escape(w)}</span>' for w in top_words)
                        st.markdown(f"- **High-risk words & phrases:**<br>{chips}", unsafe_allow_html=True)
                    if not top_signals and not top_words:
                        st.markdown("- Character n-gram patterns closely match known spam structures.")
                else:
                    st.write("This message reads like normal conversation without strong scam indicators:")
                    if top_words:
                        chips = "".join(f'<span class="chip-ham">{html.escape(w)}</span>' for w in top_words)
                        st.markdown(f"- **Conversational words detected:**<br>{chips}", unsafe_allow_html=True)
                    for signal in top_signals:
                        st.markdown(f"- {signal}")
                    st.markdown("- **No suspicious links, prize claims, or callback traps** outweighed its normal context.")

                reasons = ", ".join(top_words) if top_words else "Structural / character patterns"
                st.session_state.session_logs.insert(0, {
                    "Verdict": verdict_str,
                    "Spam %": f"{spam_prob:.1f}%",
                    "Script": script_label,
                    "Key Signals": reasons,
                    "Message": user_text.strip(),
                    "Time": datetime.now().strftime("%H:%M:%S"),
                })
        else:
            st.info("Paste a message or choose a preset on the left, then click **Analyze Message**.")

# ==========================================
# Session History Table
# ==========================================
st.markdown("### Session Prediction History")
if st.session_state.session_logs:
    history_df = pd.DataFrame(st.session_state.session_logs[:25])
    st.dataframe(history_df, use_container_width=True, hide_index=True)
else:
    st.caption("No messages analyzed in this session yet. Test a message above to see the breakdown here.")