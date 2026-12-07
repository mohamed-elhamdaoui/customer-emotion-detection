"""Streamlit app: customer emotion detection (decision-support tool)."""

import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from emotion_detection.inference import (  # noqa: E402
    BUSINESS_ACTIONS,
    REVIEW_THRESHOLD,
    InferenceError,
    load_inference_assets,
    predict_message,
)

MAX_FILE_ROWS = 200
TEXT_COLUMNS = ("text", "message", "review", "comment", "content")
EXAMPLES = {
    "Joy": "i feel so happy and grateful today",
    "Anger": "i am not happy with my order and i am furious",
    "Fear": "i am worried that my payment was not received",
    "Sadness": "i feel disappointed and sad about this delay",
    "Love": "i love this shop and i feel so close to the team",
    "Surprise": "i am amazed that the parcel arrived so early",
}

st.set_page_config(page_title="Customer Emotion Detection", page_icon="💬", layout="wide")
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

with st.sidebar:
    st.header("About")
    st.write("Reads a short English customer message, finds its main emotion among six, and suggests how to handle it.")
    st.subheader("Suggested action per emotion")
    st.table(pd.Series(BUSINESS_ACTIONS, name="Action"))
    st.subheader("Final model")
    st.write("Word2Vec Skip-Gram + LSTM, chosen among six configurations.")
    st.write("Test split: accuracy 0.9285, macro-F1 0.8956, recall of anger 0.9673 and of fear 0.8616.")
    st.subheader("Limits")
    st.write(
        "Trained on Twitter text, not customer-support messages. "
        "The model can be confidently wrong, so a human should review important cases."
    )


def show_result(result):
    if result["needs_review"]:
        st.warning(
            "Human review recommended: low confidence or many unknown words. "
            "The action below is only a suggestion."
        )
    col_emotion, col_score = st.columns(2)
    col_emotion.metric("Predicted emotion", result["emotion"])
    col_score.metric("Model score", f"{result['confidence']:.1%}")
    action_text = f"Suggested business action: **{result['action']}**"
    if result["emotion"] in ("anger", "fear"):
        st.error(action_text)
    else:
        st.success(action_text)
    st.caption(
        f"Unknown-word share: {result['oov_share']:.0%}. "
        f"Review threshold: {REVIEW_THRESHOLD:.0%} (configurable, not tuned)."
    )
    scores = pd.Series(result["probabilities"], name="score").sort_values(ascending=False)
    st.bar_chart(scores, horizontal=True, height=280)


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
    left, right = st.columns(2, gap="large")
    with left:
        st.caption("Examples (written for this demo, not taken from the dataset):")
        for row_start in range(0, len(EXAMPLES), 3):
            columns = st.columns(3)
            for column, (label, example) in zip(columns, list(EXAMPLES.items())[row_start:row_start + 3]):
                if column.button(label, key="ex_" + label, use_container_width=True):
                    st.session_state["message"] = example
        message = st.text_area("Customer message (English)", height=160, key="message")
        predict_clicked = st.button("Predict", key="single", type="primary")
    with right:
        if predict_clicked:
            try:
                show_result(predict_message(message, assets))
            except InferenceError as error:
                st.error(str(error))
        else:
            st.info("Type a message or click an example, then press Predict.")

with tab_file:
    uploaded = st.file_uploader("Upload a .txt (one message per line) or a .csv with a text column", type=None)
    if uploaded is not None and st.button("Predict file", key="file", type="primary"):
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
            valid = table[table["emotion"] != "n/a"]
            col_a, col_b = st.columns(2)
            col_a.metric("Messages processed", len(table))
            col_b.metric("Need human review", int(table["needs_review"].sum()))
            chart_col, table_col = st.columns([1, 2], gap="large")
            with chart_col:
                if len(valid):
                    st.bar_chart(valid["emotion"].value_counts(), horizontal=True, height=300)
            with table_col:
                st.dataframe(table, use_container_width=True)
            st.download_button("Download results (CSV)", table.to_csv(index=False).encode("utf-8"),
                               "predictions.csv", "text/csv")
        except InferenceError as error:
            st.error(str(error))
