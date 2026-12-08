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
    page_title="ThreatTrace - Multilingual Spam Detector",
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
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 1.4rem 1.75rem;
        margin-bottom: 1.4rem;
        color: #0F172A;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .hero-title {
        font-size: 1.7rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: #475569;
        font-size: 0.95rem;
        margin: 0;
    }
    .lang-pill {
        display: inline-block;
        background: #F1F5F9;
        color: #1E293B;
        border: 1px solid #CBD5E1;
        border-radius: 999px;
        padding: 0.18rem 0.7rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-top: 0.7rem;
    }
    /* Semantic Status Banners: Red (Spam), Amber (Warning), Green (Ham) */
    .verdict-spam {
        background: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 6px solid #DC2626;
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
        color: #7F1D1D;
    }
    .verdict-warn {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 6px solid #D97706;
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
        color: #78350F;
    }
    .verdict-ham {
        background: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-left: 6px solid #16A34A;
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
        color: #14532D;
    }
    .verdict-title {
        font-size: 1.22rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .verdict-sub {
        font-size: 0.9rem;
        margin: 0;
    }
    /* High-Contrast Semantic Keyword Chips */
    .chip-spam {
        display: inline-block;
        background: #FEF2F2;
        color: #B91C1C;
        border: 1px solid #FCA5A5;
        border-radius: 6px;
        padding: 0.15rem 0.55rem;
        font-family: monospace;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.2rem 0.3rem 0.2rem 0;
    }
    .chip-warn {
        display: inline-block;
        background: #FFFBEB;
        color: #B45309;
        border: 1px solid #FCD34D;
        border-radius: 6px;
        padding: 0.15rem 0.55rem;
        font-family: monospace;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.2rem 0.3rem 0.2rem 0;
    }
    .chip-ham {
        display: inline-block;
        background: #F0FDF4;
        color: #15803D;
        border: 1px solid #86EFAC;
        border-radius: 6px;
        padding: 0.15rem 0.55rem;
        font-family: monospace;
        font-size: 0.85rem;
        font-weight: 600;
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


def explain_prediction(cleaned_text, is_risky):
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
            if (is_risky and score > 0) or (not is_risky and score < 0):
                detected_signals.append((abs(score), SPECIAL_TOKEN_DESCRIPTIONS[parts[0]]))
        elif not any(p in SPECIAL_TOKEN_DESCRIPTIONS for p in parts):
            if is_risky and score > 0:
                keyword_impacts.append((score, token))
            elif not is_risky and score < 0:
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
        help="Messages at or above this spam probability are flagged as SPAM. Scores within 15% below trigger an amber warning."
    )
    warn_floor = max(10, spam_threshold - 15)
    st.caption(f"Warning band: **{warn_floor}% - {spam_threshold - 1}%** | Spam cutoff: **{spam_threshold}%+**")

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
    <div class="hero-title">ThreatTrace - Multilingual Spam & Phishing Detector</div>
    <p class="hero-subtitle">High-contrast NLP classification with semantic risk tiers and feature attribution.</p>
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

                is_spam = spam_prob >= spam_threshold
                is_borderline = (not is_spam) and (spam_prob >= warn_floor)
                verdict_str = "SPAM" if is_spam else ("WARNING" if is_borderline else "HAM")

                if is_spam:
                    st.markdown(f"""
                    <div class="verdict-spam">
                        <div class="verdict-title">SPAM / PHISHING DETECTED</div>
                        <p class="verdict-sub">Spam risk is <b>{spam_prob:.1f}%</b> (exceeds your {spam_threshold}% threshold).</p>
                    </div>
                    """, unsafe_allow_html=True)
                elif is_borderline:
                    st.markdown(f"""
                    <div class="verdict-warn">
                        <div class="verdict-title">WARNING - BORDERLINE SUSPICIOUS</div>
                        <p class="verdict-sub">Spam risk is <b>{spam_prob:.1f}%</b> (below your {spam_threshold}% spam cutoff, but contains elevated risk signals).</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="verdict-ham">
                        <div class="verdict-title">HAM - SAFE MESSAGE</div>
                        <p class="verdict-sub">Safe confidence is <b>{ham_prob:.1f}%</b> (well below your {spam_threshold}% spam threshold).</p>
                    </div>
                    """, unsafe_allow_html=True)

                m1, m2, m3 = st.columns(3)
                m1.metric("Spam Risk", f"{spam_prob:.1f}%")
                m2.metric("Safe Confidence", f"{ham_prob:.1f}%")
                m3.metric("Status", verdict_str)

                st.progress(int(round(spam_prob)))

                is_risky = is_spam or is_borderline
                top_signals, top_words = explain_prediction(cleaned, is_risky)
                st.markdown("#### Why this classification?")

                if is_spam:
                    st.write("This message contains patterns strongly associated with unsolicited or fraudulent messages:")
                    for signal in top_signals:
                        st.markdown(f"- {signal}")
                    if top_words:
                        chips = "".join(f'<span class="chip-spam">{html.escape(w)}</span>' for w in top_words)
                        st.markdown(f"- **High-risk words & phrases:**<br>{chips}", unsafe_allow_html=True)
                    if not top_signals and not top_words:
                        st.markdown("- Character n-gram patterns closely match known spam structures.")
                elif is_borderline:
                    st.write("This message sits in the amber review zone due to mixed signals:")
                    for signal in top_signals:
                        st.markdown(f"- {signal}")
                    if top_words:
                        chips = "".join(f'<span class="chip-warn">{html.escape(w)}</span>' for w in top_words)
                        st.markdown(f"- **Flagged words & phrases:**<br>{chips}", unsafe_allow_html=True)
                    if not top_signals and not top_words:
                        st.markdown("- Moderate similarity to promotional or automated message templates.")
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