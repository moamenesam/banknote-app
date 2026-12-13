"""Banknote check - DAI313 Section 4, Teachable Machine Phase 2 (model V2).

Model: model_v2.tflite (Teachable Machine export, 160x160 input, raw 0..255).
Preprocessing and the 0.70 "not sure" gate are copied from
DAI313_Section4_Deploy_and_Test.ipynb (prep_v2 / app_answer).
"""

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tflite_runtime.interpreter import Interpreter

MODEL_PATH = "model_v2.tflite"
CLASSES = ["100 EGP", "200 EGP", "Not 100 or 200"]          # model output order (labels_v2.txt)
PLAIN = {"100 EGP": "100 EGP", "200 EGP": "200 EGP", "Not 100 or 200": "Not money"}
MIN_CONF = 0.70                                              # same gate as the notebook
SIZE = (160, 160)                                            # model_v2.tflite input size

try:                                                         # HEIC photos from an iPhone gallery
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIC = True
except Exception:
    HEIC = False

st.set_page_config(page_title="Is it 100 or 200?", page_icon="💵", layout="centered")


@st.cache_resource(show_spinner=False)
def model_bytes():
    with open(MODEL_PATH, "rb") as f:
        return f.read()


def interpreter():
    """One interpreter per browser session - a tflite interpreter is not thread-safe."""
    if "interp" not in st.session_state:
        it = Interpreter(model_content=model_bytes())
        it.allocate_tensors()
        st.session_state.interp = (
            it,
            it.get_input_details()[0]["index"],
            it.get_output_details()[0]["index"],
        )
    return st.session_state.interp


def prep(img):
    """Centre crop to a square, then resize to 160x160, RGB, raw 0..255 (prep_v2 in the notebook)."""
    im = ImageOps.fit(img.convert("RGB"), SIZE, method=Image.BICUBIC)
    return np.asarray(im, dtype=np.float32)


def predict(img):
    it, in_idx, out_idx = interpreter()
    it.set_tensor(in_idx, prep(img)[None])
    it.invoke()
    return it.get_tensor(out_idx)[0]


st.markdown(
    "<h1 style='font-size:2.1rem;line-height:1.2;margin-bottom:.2rem'>Is it 100 or 200?</h1>"
    "<p style='color:#555;margin-top:0'>Teachable Machine model V2 &middot; answers "
    "<b>100 EGP</b>, <b>200 EGP</b> or <b>Not money</b>, and says <b>not sure</b> "
    "below 70% confidence.</p>",
    unsafe_allow_html=True,
)

types = ["jpg", "jpeg", "png", "webp"] + (["heic", "heif"] if HEIC else [])
tab_cam, tab_up = st.tabs(["📷 Camera", "🖼️ Upload a photo"])
with tab_cam:
    shot = st.camera_input("Point the camera at the banknote, then take the photo", key="cam")
with tab_up:
    uploaded = st.file_uploader("Pick a photo", type=types, key="up")

source = shot if shot is not None else uploaded

if source is None:
    st.info("Take a photo or upload one to check a banknote.")
    st.stop()

try:
    img = Image.open(source)
    img.load()
except Exception:
    st.error("That file could not be opened as an image. Try a JPG or PNG photo.")
    st.stop()

prob = predict(img)
best = int(np.argmax(prob))
conf = float(prob[best])
sure = conf >= MIN_CONF

left, right = st.columns([1, 1.15], gap="large")
with left:
    st.image(img, caption="the photo")
with right:
    if sure:
        st.markdown(
            f"<div style='background:#e7f6ec;border-left:8px solid #1f9d55;padding:.9rem 1rem;"
            f"border-radius:10px'>"
            f"<div style='font-size:.85rem;color:#1f7a43;letter-spacing:.04em'>THE MODEL SAYS</div>"
            f"<div style='font-size:2.3rem;font-weight:700;line-height:1.1'>{PLAIN[CLASSES[best]]}</div>"
            f"<div style='font-size:1.05rem;color:#1f7a43'>confidence {conf:.0%}</div></div>",
            unsafe_allow_html=True,
        )
        if CLASSES[best] == "Not 100 or 200":
            st.caption("Neither a 100 nor a 200 EGP note.")
    else:
        st.markdown(
            f"<div style='background:#fff4e5;border-left:8px solid #d97706;padding:.9rem 1rem;"
            f"border-radius:10px'>"
            f"<div style='font-size:.85rem;color:#9a5b06;letter-spacing:.04em'>THE MODEL SAYS</div>"
            f"<div style='font-size:2.3rem;font-weight:700;line-height:1.1'>Not sure</div>"
            f"<div style='font-size:1.05rem;color:#9a5b06'>nearest guess {PLAIN[CLASSES[best]]} "
            f"at {conf:.0%}, below the 70% gate</div></div>",
            unsafe_allow_html=True,
        )
        st.caption("Take the photo again with the note filling the frame in good light.")

st.markdown("**All three probabilities**")
for name, p in zip(CLASSES, prob):
    st.progress(float(p), text=f"{PLAIN[name]} - {p:.0%}")

with st.expander("How this works"):
    st.markdown(
        "- The photo is centre-cropped to a square, resized to 160x160 and fed to "
        "`model_v2.tflite` (Teachable Machine, 3 classes).\n"
        "- The model returns three probabilities. The top one is the answer, and it is only "
        "reported when it is at least **0.70**; below that the app says **not sure**.\n"
        "- Same preprocessing and same gate as `DAI313_Section4_Deploy_and_Test.ipynb`, "
        "so the answers here match the notebook.\n"
        "- On the 21 unseen test photos the model got 16 right (76.2%). It is weakest on "
        "100 EGP notes, so expect \"not sure\" more often on those."
    )

st.caption("DAI313 Section 4 · Teachable Machine Phase 2 · model V2")
