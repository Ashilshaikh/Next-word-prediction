import pickle

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Next Word Prediction", page_icon="✍️", layout="centered")


@st.cache_resource
def load_artifacts():
    model = load_model("lstm_model.h5")
    with open("tokenizer.pickle", "rb") as file:
        tokenizer = pickle.load(file)
    with open("max_len.pickle", "rb") as file:
        max_len = pickle.load(file)
    return model, tokenizer, max_len


model, tokenizer, max_len = load_artifacts()
index_to_word = {index: word for word, index in tokenizer.word_index.items()}


def predict_next_words(seed_text, num_words):
    result_text = seed_text
    for _ in range(num_words):
        token_list = tokenizer.texts_to_sequences([result_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_len, padding="pre")
        probabilities = model.predict(token_list, verbose=0)
        predicted_index = np.argmax(probabilities, axis=-1)[0]
        next_word = index_to_word.get(predicted_index, "")
        if not next_word:
            break
        result_text += " " + next_word
    return result_text


st.markdown("""
<style>
.block-container{max-width:850px;padding-top:2.2rem;padding-bottom:3rem}
[data-testid="stAppViewContainer"]{background:radial-gradient(ellipse at 10% 0%,rgba(99,102,241,.14),transparent 40%)}
.eyebrow{color:#6366f1;font-weight:750;letter-spacing:.13em;font-size:.76rem}
.hero{border:1px solid rgba(99,102,241,.25);border-radius:22px;padding:25px 28px;background:linear-gradient(120deg,rgba(99,102,241,.13),transparent);margin:12px 0 22px}
[data-testid="stButton"] button{border-radius:12px;min-height:3rem;font-weight:700}
.output-card{border:1px solid rgba(99,102,241,.28);border-radius:18px;padding:20px 24px;background:rgba(99,102,241,.08)}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="eyebrow">WRITING ASSISTANT · NEXT WORD</div><div class="hero">', unsafe_allow_html=True)
st.title("Keep your thought going")
st.markdown("Enter a phrase and choose how many words the model should suggest.", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

with st.form("next_word_form"):
    seed_text = st.text_area("Starting phrase", placeholder="For example: I am looking forward to", height=120, max_chars=1000)
    num_words = st.slider("Words to generate", min_value=1, max_value=20, value=5)
    submitted = st.form_submit_button("Continue writing", type="primary", use_container_width=True)

if submitted:
    if not seed_text.strip():
        st.warning("Enter a starting phrase first.")
    else:
        with st.spinner("Generating a continuation…"):
            output = predict_next_words(seed_text.strip(), num_words)
        if output.strip() == seed_text.strip():
            st.info("The model couldn’t suggest a continuation for that phrase. Try different wording.")
        else:
            st.markdown('<div class="output-card">', unsafe_allow_html=True)
            st.caption("SUGGESTED CONTINUATION")
            st.markdown(f"### {output}")
            st.markdown("</div>", unsafe_allow_html=True)
st.caption("Suggestions are automated and may not match your intended meaning.")
