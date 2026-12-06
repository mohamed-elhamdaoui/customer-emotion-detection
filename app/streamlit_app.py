"""Streamlit app: customer emotion detection (decision-support tool)."""

import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from emotion_detection.inference import (  # noqa: E402
    REVIEW_THRESHOLD,
    InferenceError,
    load_inference_assets,
    predict_message,
)

MAX_FILE_ROWS = 200
TEXT_COLUMNS = ("text", "message", "review", "comment", "content")

st.set_page_config(page_title="Customer Emotion Detection", page_icon="💬")
st.title("Customer Emotion Detection")
st.caption(
    "Decision-support tool: scores come from the model and are not certainties. "
    "Ambiguous or low-confidence messages should be checked by a human."
)


@st.cache_resource(show_spinner="Loading model...")
def get_assets():
    return load_inference_assets()


try:
    assets = get_assets()
except InferenceError as error:
    st.error(f"The model or its artifacts could not be loaded. {error}")
    st.stop()
except Exception as error:  # unexpected loading problem
    st.error(f"Unexpected error while loading the model: {error}")
    st.stop()


def show_result(result):
    if result["needs_review"]:
        st.warning(
            "Human review recommended: low confidence or many unknown words. "
            "The action below is only a suggestion."
        )
    st.subheader(f"Predicted emotion: {result['emotion']}")
    st.write(f"Model score: {result['confidence']:.1%}")
    st.write(f"Suggested business action: **{result['action']}**")
    st.caption(f"Unknown-word share: {result['oov_share']:.0%}. Review threshold: {REVIEW_THRESHOLD:.0%} (configurable, not tuned).")
    st.bar_chart(pd.Series(result["probabilities"], name="score"))


def read_file(uploaded):
    name = uploaded.name.lower()
    raw = uploaded.getvalue()
    if not name.endswith((".txt", ".csv")):
        raise InferenceError("Unsupported file type. Please upload a .txt or .csv file.")
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise InferenceError("The file is not valid UTF-8 text. Please save it as UTF-8.")
    if name.endswith(".txt"):
        texts = [line.strip() for line in content.splitlines() if line.strip()]
    else:
        try:
            frame = pd.read_csv(io.StringIO(content))
        except Exception:
            raise InferenceError("The CSV file could not be read.")
        column = next((c for c in frame.columns if str(c).lower() in TEXT_COLUMNS), None)
        if column is None:
            raise InferenceError(f"No text column found. Name one of: {', '.join(TEXT_COLUMNS)}.")
        texts = frame[column].dropna().astype(str).tolist()
    if not texts:
        raise InferenceError("The file contains no messages.")
    return texts


tab_single, tab_file = st.tabs(["One message", "File (.txt / .csv)"])

with tab_single:
    message = st.text_area("Customer message (English)", height=120)
    if st.button("Predict", key="single"):
        try:
            show_result(predict_message(message, assets))
        except InferenceError as error:
            st.error(str(error))

with tab_file:
    uploaded = st.file_uploader("Upload a .txt (one message per line) or a .csv with a text column", type=None)
    if uploaded is not None and st.button("Predict file", key="file"):
        try:
            texts = read_file(uploaded)
            if len(texts) > MAX_FILE_ROWS:
                st.info(f"Only the first {MAX_FILE_ROWS} of {len(texts)} messages are processed.")
                texts = texts[:MAX_FILE_ROWS]
            rows = []
            for text in texts:
                try:
                    r = predict_message(text, assets)
                    rows.append({"message": text, "emotion": r["emotion"], "score": round(r["confidence"], 3),
                                 "needs_review": r["needs_review"], "action": r["action"]})
                except InferenceError as error:
                    rows.append({"message": text, "emotion": "n/a", "score": None, "needs_review": True, "action": str(error)})
            table = pd.DataFrame(rows)
            st.dataframe(table, use_container_width=True)
            st.download_button("Download results (CSV)", table.to_csv(index=False).encode("utf-8"),
                               "predictions.csv", "text/csv")
        except InferenceError as error:
            st.error(str(error))
