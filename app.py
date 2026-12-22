from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import streamlit as st
import torch

from features import Extractor, LEN, SR, make_head

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "best_model.pt"

st.set_page_config(page_title="VoiceTrace", page_icon="🎙️", layout="wide")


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
    return np.array(probabilities)


st.title("VoiceTrace")
st.write("Check a voice recording for signs of synthetic speech.")
st.caption("Research demo · Audio is processed on the app server. Results are estimates.")

check_tab, exp_tab, info_tab = st.tabs(["Check audio", "Experiments", "About the model"])
with check_tab:
    upload = st.file_uploader(
        "Upload an audio clip", type=["wav", "mp3", "flac", "ogg", "m4a", "aac"],
        help="Up to 60 seconds are analyzed. WAV is recommended.",
    )
    recording = st.audio_input("Or record your voice")
    source = upload if upload is not None else recording
    if not CHECKPOINT.is_file():
        st.warning("Add best_model.pt to the repository to enable analysis. See README.md.")
    if source is not None:
        st.audio(source.getvalue())
        if st.button("Analyze audio", type="primary", disabled=not CHECKPOINT.is_file()):
            import io

            try:
                samples, _ = librosa.load(io.BytesIO(source.getvalue()), sr=SR, mono=True, duration=60)
                if len(samples) < SR // 2 or not np.isfinite(samples).all():
                    raise ValueError("Use a valid clip of at least 0.5 seconds.")
            except Exception:
                st.error("Could not decode this clip. Try a WAV file of at least 0.5 seconds.")
                st.stop()
            try:
                with st.spinner("Loading the model and analyzing audio. The first run can take a while."):
                    extractor, head, ck = load_model()
                    probs = analyze(samples, extractor, head, ck)
            except Exception as exc:
                st.error("Model loading or analysis failed. Check the app logs and checkpoint.")
                st.exception(exc)
                st.stop()
            t = float(ck["threshold"])
            # Match the notebook's threshold adjustment before averaging segments.
            adjusted = np.where(probs >= t, 0.5 + 0.5 * (probs - t) / (1 - t + 1e-9),
                                0.5 * probs / (t + 1e-9))
            score = float(adjusted.mean())
            st.metric("Prediction", "Likely synthetic" if score >= 0.5 else "Likely real")
            st.caption("Threshold-adjusted model score. This is not a calibrated probability or proof.")
            st.progress(score, text=f"Synthetic score: {score:.1%}")
            st.subheader("Scores by segment")
            st.line_chart({"Synthetic score": adjusted}, x_label="Two-second segment", y_label="Score",
                          alt="Threshold-adjusted synthetic score for each two-second segment")
            st.subheader("Waveform")
            stride = max(1, len(samples) // 2000)
            st.line_chart({"Amplitude": samples[::stride]}, x_label="Sample group", alt="Audio waveform")
            mel = librosa.power_to_db(librosa.feature.melspectrogram(y=samples, sr=SR), ref=np.max)
            st.image(np.flipud((np.clip(mel, -80, 0) + 80) / 80),
                     caption="Mel spectrogram, low frequencies at the bottom",
                     alt="Mel spectrogram of the uploaded audio")
with exp_tab:
    results_path = ROOT / "results.csv"
    if results_path.is_file():
        try:
            results = pd.read_csv(results_path)
            st.dataframe(results, hide_index=True, alt="Experiment results")
            columns = [c for c in ("dev", "test_for", "test_itw") if c in results.columns]
            if "experiment" in results.columns and columns:
                st.bar_chart(results.set_index("experiment")[columns])
        except (ValueError, OSError) as exc:
            st.error(f"Could not read results.csv: {exc}")
    else:
        st.info("Add results.csv from the notebook to display experiment results.")
with info_tab:
    st.write("The notebook uses a frozen XLS-R feature extractor and a trained classifier head.")
    st.write("Each two-second segment is evaluated separately. Performance can vary across speakers, recording conditions and unseen generators.")
    st.markdown("[XLS-R model on Hugging Face](https://huggingface.co/facebook/wav2vec2-xls-r-300m)")
