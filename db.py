import os
import pandas as pd
import psycopg
from psycopg.conninfo import make_conninfo
from dotenv import load_dotenv

load_dotenv()


def _get_config(key, default=""):
    """Read from environment variables first, then Streamlit Cloud secrets."""
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def get_connection():
    """Use cloud DATABASE_URL if set; otherwise fall back to local PostgreSQL."""
    database_url = _get_config("DATABASE_URL")
    if database_url:
        return psycopg.connect(database_url, connect_timeout=10)

    conninfo = make_conninfo(
        host=_get_config("DB_HOST", "localhost"),
        port=_get_config("DB_PORT", "5432"),
        dbname=_get_config("DB_NAME", "spam_detector_db"),
        user=_get_config("DB_USER", "postgres"),
        password=_get_config("DB_PASSWORD", ""),
    )
    return psycopg.connect(conninfo, connect_timeout=5)


def init_db():
    """Verify connection and auto-create the prediction_logs table if missing."""
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS prediction_logs (
                        id SERIAL PRIMARY KEY,
                        message_text TEXT NOT NULL,
                        detected_script VARCHAR(60),
                        prediction VARCHAR(10) NOT NULL,
                        spam_probability NUMERIC(5, 2) NOT NULL,
                        ham_probability NUMERIC(5, 2) NOT NULL,
                        threshold_used INTEGER NOT NULL,
                        top_reasons TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)
        return True, "Connected to PostgreSQL"
    except Exception as e:
        return False, str(e)


def save_prediction(
    message_text,
    detected_script,
    prediction,
    spam_prob,
    ham_prob,
    threshold_used,
    top_reasons,
):
    """Save a single prediction row to PostgreSQL."""
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO prediction_logs (
                        message_text, detected_script, prediction,
                        spam_probability, ham_probability, threshold_used, top_reasons
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        message_text,
                        detected_script,
                        prediction,
                        round(float(spam_prob), 2),
                        round(float(ham_prob), 2),
                        int(threshold_used),
                        top_reasons,
                    ),
                )
        return True
    except Exception:
        return False


def get_stats():
    """Return total, spam, and ham counts from PostgreSQL."""
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT
                        COUNT(*) AS total,
                        COUNT(*) FILTER (WHERE prediction = 'SPAM') AS spam_count,
                        COUNT(*) FILTER (WHERE prediction = 'HAM') AS ham_count
                    FROM prediction_logs;
                """)
                total, spam_count, ham_count = cur.fetchone()
                return {"total": total, "spam": spam_count, "ham": ham_count}
    except Exception:
        return {"total": 0, "spam": 0, "ham": 0}


def get_history_df(limit=25):
    """Fetch recent logs and return a formatted DataFrame ready for Streamlit."""
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        id,
                        prediction,
                        spam_probability,
                        detected_script,
                        top_reasons,
                        message_text,
                        created_at
                    FROM prediction_logs
                    ORDER BY created_at DESC
                    LIMIT %s;
                    """,
                    (limit,),
                )
                rows = cur.fetchall()
    except Exception:
        return pd.DataFrame()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(
        rows,
        columns=["ID", "Verdict", "Spam %", "Script", "Key Signals", "Message", "Timestamp"],
    )
    df["Verdict"] = df["Verdict"].apply(lambda v: "🚨 SPAM" if v == "SPAM" else "✅ HAM")
    df["Spam %"] = df["Spam %"].apply(lambda p: f"{float(p):.1f}%")
    df["Timestamp"] = pd.to_datetime(df["Timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    return df


def clear_logs():
    """Delete all stored logs and reset the ID sequence."""
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE prediction_logs RESTART IDENTITY;")
        return True
    except Exception:
        return False


if __name__ == "__main__":
    ok, msg = init_db()
    if ok:
        print(f"✅ {msg}")
        print("📊 Current DB Stats:", get_stats())
    else:
        print(f"❌ Connection failed: {msg}")