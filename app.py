from pathlib import Path
import io

import librosa
import numpy as np
import streamlit as st
import torch

from features import Extractor, LEN, SR, make_head

CHECKPOINT = Path(__file__).resolve().parent / "best_model.pt"
st.set_page_config(page_title="VoiceTrace", page_icon="🎙️")


@st.cache_resource
def load_model():
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    head = make_head(**ck["cfg"])
    head.load_state_dict(ck["state"])
    head.eval()
    return Extractor(), head, ck


def analyze(samples, extractor, head, ck):
    chunks = []
    for start in range(0, len(samples), LEN):
        chunk = samples[start:start + LEN]
        if start and len(chunk) < SR:
            break
        chunks.append(np.pad(chunk, (0, LEN - len(chunk))))
    probabilities = []
    with torch.inference_mode():
        for chunk in chunks:
            f = extractor(torch.from_numpy(chunk[None, :].astype("float32")))[:, ck["layer"]]
            f = (f - ck["mean"]) / ck["std"]
            probabilities.append(float(torch.softmax(head(f), 1)[0, 0]))
    probs = np.array(probabilities)
    t = float(ck["threshold"])
    adjusted = np.where(probs >= t, 0.5 + 0.5 * (probs - t) / (1 - t + 1e-9),
                        0.5 * probs / (t + 1e-9))
    return float(adjusted.mean())


st.title("VoiceTrace")
st.caption("Upload or record a voice clip. The result is a model estimate.")
upload = st.file_uploader("Upload audio", type=["wav", "mp3", "flac", "ogg", "m4a", "aac"])
recording = st.audio_input("Or record your voice")
source = upload if upload is not None else recording
if source is not None:
    if st.button("Check audio", type="primary"):
        try:
            samples, _ = librosa.load(io.BytesIO(source.getvalue()), sr=SR, mono=True, duration=60)
            if len(samples) < SR // 2 or not np.isfinite(samples).all():
                raise ValueError("Invalid audio")
        except Exception:
            st.error("Could not read this clip. Try a WAV file of at least 0.5 seconds.")
            st.stop()
        try:
            with st.spinner("Analyzing audio..."):
                extractor, head, ck = load_model()
                score = analyze(samples, extractor, head, ck)
        except Exception:
            st.error("Analysis failed. Please try again.")
            st.stop()
        st.subheader("Fake" if score >= 0.5 else "Not fake")
        st.caption("This prediction is an estimate and may be wrong.")
