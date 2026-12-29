import html
import io
import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
#import tensorflow as tf
from PIL import Image

IMG_SIZE = 224
CONFIDENCE_MIN = 0.60
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")  # optional

with open("diseases_ne.json", encoding="utf-8") as f:
    KB = json.load(f)
with open("labels.json", encoding="utf-8") as f:
    LABELS = json.load(f)


@st.cache_resource
def load_model():
    import tensorflow as tf
    return tf.keras.models.load_model("plant_model.keras")


def predict(image_bytes: bytes, top_k: int = 3):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
    probs = load_model().predict(x, verbose=0)[0]
    top = np.argsort(probs)[::-1][:top_k]
    return [(LABELS[i], float(probs[i])) for i in top]


def gemini_nepali_explanation(label: str) -> str:
    """Fallback for labels missing from diseases_ne.json."""
    if not GEMINI_API_KEY:
        return "यो रोगको बारेमा जानकारी उपलब्ध छैन।"
    from google import genai

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = (
        f"बिरुवाको रोग: {label}\n"
        "नेपाली भाषामा किसानले बुझ्ने सरल शब्दमा लक्षण र रोकथामका उपाय छोटकरीमा लेख्नुहोस्। "
        "औषधिको मात्रा नलेख्नुहोस्; नजिकको कृषि प्राविधिकसँग सल्लाह लिन भन्नुहोस्।"
    )
    return client.models.generate_content(model="gemini-2.5-flash", contents=prompt).text


# ---------------------------- UI ----------------------------
LEAF = (
    '<svg viewBox="0 0 100 100" aria-hidden="true">'
    '<path d="M12 88C10 40 40 10 92 8C90 60 60 90 12 88Z" fill="#1F6B45"/>'
    '<path d="M12 88L80 20M32 68L32 42M32 68L58 68M49 51L49 30M49 51L72 51M65 35L65 20M65 35L80 35" '
    'stroke="#BFE3B4" stroke-width="1.4" fill="none" stroke-linecap="round"/></svg>'
)


def show(markup: str):
    st.markdown(markup, unsafe_allow_html=True)


st.set_page_config(page_title="पात वैद्य · Paat Vaidhya", page_icon="🌿")
show(f"<style>{Path('style.css').read_text(encoding='utf-8')}</style>")
show(
    f'<div class="hero">{LEAF}<div class="name">पात वैद्य</div>'
    '<p class="latin">Paat Vaidhya</p>'
    '<p class="lead">बिरुवाको पातको फोटो खिच्नुहोस् वा अपलोड गर्नुहोस्, रोग पहिचान गरौँ।</p></div>'
)

UPLOAD, CAMERA = "🖼️ फोटो अपलोड", "📷 क्यामेरा"
source = st.segmented_control(
    "फोटो कसरी दिने?", [UPLOAD, CAMERA], default=UPLOAD, label_visibility="collapsed"
)
# Only one input is shown, so an old camera shot never overrides a new upload.
if source == CAMERA:
    photo = st.camera_input("पातको फोटो खिच्नुहोस्")
else:
    photo = st.file_uploader("फोटो छान्नुहोस्", type=["jpg", "jpeg", "png"])

if photo:
    image_bytes = photo.getvalue()
    st.image(image_bytes, width="stretch")

    with st.spinner("जाँच गर्दैछु..."):
        results = predict(image_bytes)

    top_label, top_conf = results[0]
    unsure = top_conf < CONFIDENCE_MIN
    info = KB.get(top_label)

    if unsure:
        show('<div class="notice">म पक्का हुन सकिनँ। कृपया एउटै पातको नजिकबाट, राम्रो उज्यालोमा फेरि फोटो खिच्नुहोस्।</div>')

    kind = "बिरुवाको अवस्था" if top_label.endswith("healthy") else "सम्भावित रोग"
    name = html.escape(info["name_ne"] if info else top_label)
    pct = f"{top_conf * 100:.0f}%"
    show(
        f'<div class="result{" unsure" if unsure else ""}"><div class="kind">{kind}</div>'
        f'<div class="disease">{name}</div>'
        f'<div class="meter-row"><span>विश्वसनीयता</span><span>{pct}</span></div>'
        f'<div class="meter"><span style="width:{pct}"></span></div></div>'
    )

    if info:
        show(f'<div class="section">लक्षण</div><p class="body">{html.escape(info["symptoms_ne"])}</p>')
        steps = "".join(f"<li>{html.escape(a)}</li>" for a in info["actions_ne"])
        show(f'<div class="section">के गर्ने?</div><ol class="steps">{steps}</ol>')
    else:
        st.info("यो जानकारी AI ले बनाएको हो।")
        st.write(gemini_nepali_explanation(top_label))

    with st.expander("अन्य सम्भावनाहरू"):
        for label, conf in results[1:]:
            other = html.escape(KB.get(label, {}).get("name_ne", label))
            show(f'<div class="other"><span>{other}</span><span>{conf * 100:.0f}%</span></div>')

if not photo:
    show(
        '<div class="crops">अहिले जाँच गर्न सकिने बाली: <b>🍅 गोलभेँडा</b><b>🥔 आलु</b></div>'
        '<div class="tips">'
        '<div><span>☀️</span>उज्यालोमा खिच्नुहोस्</div>'
        '<div><span>🍃</span>एउटा मात्र पात राख्नुहोस्</div>'
        '<div><span>🔍</span>नजिकबाट खिच्नुहोस्</div>'
        '</div>'
    )
show('<div class="foot">⚠️ यो सहयोगी उपकरण हो। औषधि प्रयोग गर्नुअघि नजिकको कृषि सेवा केन्द्र वा प्राविधिकसँग सल्लाह लिनुहोस्।</div>')
