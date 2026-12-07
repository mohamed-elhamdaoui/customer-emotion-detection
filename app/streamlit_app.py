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
    action_text = f"Suggested business action: **{result['action']}**"
    if result["emotion"] in ("anger", "fear"):
        st.error(action_text)
    else:
        st.success(action_text)
    st.caption(f"Unknown-word share: {result['oov_share']:.0%}. Review threshold: {REVIEW_THRESHOLD:.0%} (configurable, not tuned).")
    st.bar_chart(pd.Series(result["probabilities"], name="score").sort_values(ascending=False))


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
    EXAMPLES = {
        "Joy": "i feel so happy and grateful today",
        "Anger": "i am not happy with my order and i am furious",
        "Fear": "i am worried that my payment was not received",
        "Sadness": "i feel disappointed and sad about this delay",
        "Love": "i love this shop and i feel so close to the team",
        "Surprise": "i am amazed that the parcel arrived so early",
    }
    st.caption("Examples (written for this demo, not taken from the dataset):")
    columns = st.columns(len(EXAMPLES))
    for column, (label, example) in zip(columns, EXAMPLES.items()):
        if column.button(label, key="ex_" + label):
            st.session_state["message"] = example
    message = st.text_area("Customer message (English)", height=120, key="message")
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
            valid = table[table["emotion"] != "n/a"]
            st.write(f"Processed {len(table)} messages; {int(table['needs_review'].sum())} need human review.")
            if len(valid):
                st.bar_chart(valid["emotion"].value_counts())
            st.dataframe(table, use_container_width=True)
            st.download_button("Download results (CSV)", table.to_csv(index=False).encode("utf-8"),
                               "predictions.csv", "text/csv")
        except InferenceError as error:
            st.error(str(error))
