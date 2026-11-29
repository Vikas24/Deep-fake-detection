"""Multimodal Deepfake Detection: Streamlit front end."""
from __future__ import annotations

import os

# Sample frames across a longer part of the clip (16 frames, every 8th frame).
# This has to be set before `config` is imported by the model modules.
os.environ.setdefault("VIDEO_FRAME_STRIDE", "8")

import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Multimodal Deepfake Detection", layout="wide")

THRESHOLD = 0.5
LFS_HINT = (
    "If the message mentions a missing model or an invalid archive, the .keras / .h5 files "
    "were probably deployed as Git LFS pointers instead of real weights."
)


def p_fake(result: dict) -> float:
    """Probability of the FAKE class. config.py orders probabilities as [REAL, FAKE]."""
    return float(result["raw_probabilities"][1])


def decision(p: float) -> str:
    return "FAKE" if p >= THRESHOLD else "REAL"


def show_error(exc: Exception) -> None:
    st.error(f"{type(exc).__name__}: {exc}")
    st.caption(LFS_HINT)


def result_table(rows: list[list[str]]) -> None:
    frame = pd.DataFrame(rows, columns=["Stream", "P(fake)", "Decision", "Model"])
    st.dataframe(frame, hide_index=True, use_container_width=True)


def audio_from_video(video_bytes: bytes, filename: str) -> bytes | None:
    """Extract the soundtrack as 16 kHz mono WAV. Returns None if there is no audio track."""
    import imageio_ffmpeg

    suffix = Path(filename).suffix or ".mp4"
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / f"input{suffix}"
        target = Path(tmp) / "audio.wav"
        source.write_bytes(video_bytes)
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(source),
            "-vn", "-ac", "1", "-ar", "16000", "-t", "30", str(target),
        ]
        process = subprocess.run(command, capture_output=True, timeout=120)
        if process.returncode != 0 or not target.exists() or target.stat().st_size == 0:
            return None
        return target.read_bytes()


def raw_output(result: dict) -> dict:
    trimmed = dict(result)
    if "frame_probabilities" in trimmed:
        trimmed["frame_probabilities"] = f"[{len(trimmed['frame_probabilities'])} frames]"
    return trimmed


st.title("Multimodal Deepfake Detection")
st.caption("Image, audio and video classifiers with a simple late-fusion step for video.")

tab_video, tab_image, tab_audio = st.tabs(["Video", "Image", "Audio"])

# ---------------------------------------------------------------- video
with tab_video:
    st.subheader("Video")
    st.write(
        "The image model scores sampled frames and the audio model scores the soundtrack. "
        "The two probabilities are averaged into one combined score."
    )
    upload = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv"], key="video_upload")
    if upload is not None:
        st.video(upload)
        if st.button("Analyse video", key="video_run"):
            data = upload.getvalue()
            rows: list[list[str]] = []
            probabilities: list[float] = []
            frame_scores: list[float] = []
            details: dict[str, dict] = {}

            with st.spinner("Running models. Video can take a minute."):
                try:
                    from video_model.video_predict import predict_video_bytes

                    visual = predict_video_bytes(data, upload.name)
                    score = p_fake(visual)
                    probabilities.append(score)
                    frame_scores = [float(item[1]) for item in visual["frame_probabilities"]]
                    rows.append(["Visual (sampled frames)", f"{score:.3f}", decision(score), "image model"])
                    details["visual"] = raw_output(visual)
                except Exception as exc:  # noqa: BLE001
                    show_error(exc)

                wav = None
                try:
                    wav = audio_from_video(data, upload.name)
                except Exception as exc:  # noqa: BLE001
                    st.warning(f"Could not read the audio track: {exc}")

                if wav is None:
                    st.info("No usable audio track found. The result below is visual only.")
                else:
                    try:
                        from audio_model.audio_predict import predict_audio_bytes

                        audio = predict_audio_bytes(wav, "soundtrack.wav")
                        score = p_fake(audio)
                        probabilities.append(score)
                        rows.append(["Audio (soundtrack)", f"{score:.3f}", decision(score), "audio model"])
                        details["audio"] = raw_output(audio)
                    except Exception as exc:  # noqa: BLE001
                        show_error(exc)

            if probabilities:
                combined = sum(probabilities) / len(probabilities)
                rows.append(
                    ["Combined (mean)", f"{combined:.3f}", decision(combined), f"{len(probabilities)} stream(s)"]
                )
                left, right = st.columns([1, 2])
                left.metric("Combined P(fake)", f"{combined:.3f}")
                left.write(f"Decision: **{decision(combined)}** (threshold {THRESHOLD:.2f})")
                with right:
                    result_table(rows)
                if frame_scores:
                    st.caption("P(fake) for each sampled frame, in order through the clip")
                    st.line_chart(pd.DataFrame({"P(fake)": frame_scores}), height=200)
                with st.expander("Raw model output"):
                    st.json(details)

# ---------------------------------------------------------------- image
with tab_image:
    st.subheader("Image")
    upload = st.file_uploader("Image file", type=["jpg", "jpeg", "png", "bmp"], key="image_upload")
    if upload is not None:
        st.image(upload, width=360)
        if st.button("Analyse image", key="image_run"):
            with st.spinner("Running model."):
                try:
                    from image_model.image_predict import predict_image_bytes

                    result = predict_image_bytes(upload.getvalue(), upload.name)
                    score = p_fake(result)
                    left, right = st.columns([1, 2])
                    left.metric("P(fake)", f"{score:.3f}")
                    left.write(f"Decision: **{decision(score)}** (threshold {THRESHOLD:.2f})")
                    with right:
                        result_table([["Image", f"{score:.3f}", decision(score), "image model"]])
                    with st.expander("Raw model output"):
                        st.json(raw_output(result))
                except Exception as exc:  # noqa: BLE001
                    show_error(exc)

# ---------------------------------------------------------------- audio
with tab_audio:
    st.subheader("Audio")
    upload = st.file_uploader("Audio file", type=["wav", "mp3", "m4a", "flac"], key="audio_upload")
    if upload is not None:
        st.audio(upload)
        if st.button("Analyse audio", key="audio_run"):
            with st.spinner("Running model."):
                try:
                    from audio_model.audio_predict import predict_audio_bytes

                    result = predict_audio_bytes(upload.getvalue(), upload.name)
                    score = p_fake(result)
                    left, right = st.columns([1, 2])
                    left.metric("P(fake)", f"{score:.3f}")
                    left.write(f"Decision: **{decision(score)}** (threshold {THRESHOLD:.2f})")
                    with right:
                        result_table([["Audio", f"{score:.3f}", decision(score), "audio model"]])
                    with st.expander("Raw model output"):
                        st.json(raw_output(result))
                except Exception as exc:  # noqa: BLE001
                    show_error(exc)

# ---------------------------------------------------------------- notes
with st.expander("Method and limits"):
    st.markdown(
        """
**Models**
- Image: Keras CNN on 224 x 224 face images.
- Audio: Keras CNN on spectral features (MFCC / log-mel) of the speech signal.
- Video: the image model applied to 16 frames sampled across the clip, averaged.

**Fusion.** For video, the visual and audio probabilities are averaged with equal weight.
This is a fixed rule, not a trained fusion layer.

**Training data** (see `Datasets/Datasets.csv`): ASVspoof 2019, WaveFake, Fake-or-Real,
FakeAVCeleb, LAV-DF, 140K Real/Fake faces, StyleGAN faces, DFD.

**Limits**
- Scores are probabilities, not proof. A value near 0.50 means the model is unsure.
- Compression, low light and very short clips reduce accuracy.
- Fakes made by generators outside the training data may score as REAL.
- No lip-sync check is performed; audio and visual streams are scored independently.
"""
    )
