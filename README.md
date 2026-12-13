# Is it 100 or 200? — banknote check (DAI313 Section 4, Phase 2)

A small web app for the live demo: it takes a photo of an Egyptian banknote and answers
**100 EGP**, **200 EGP** or **Not money** (class `Not 100 or 200`), with the confidence.
Below **0.70** confidence it answers **not sure**, the same gate the section notebook uses.

- `app.py` — the Streamlit app (works on a phone browser).
- `model_v2.tflite` — Teachable Machine model V2, 160x160 input, raw 0..255.
- Preprocessing is the notebook's `prep_v2`: centre crop to a square, resize to 160x160.

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`.
