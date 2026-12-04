import io
import json
import os

import numpy as np
import streamlit as st
import tensorflow as tf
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
st.set_page_config(page_title="बिरुवा डाक्टर", page_icon="🌿")
st.title("🌿 बिरुवा डाक्टर")
st.write("बिरुवाको पातको फोटो खिच्नुहोस् वा अपलोड गर्नुहोस्, रोग पहिचान गरौँ।")

tab_cam, tab_up = st.tabs(["📷 क्यामेरा", "🖼️ फोटो अपलोड"])
with tab_cam:
    cam = st.camera_input("पातको फोटो खिच्नुहोस्")
with tab_up:
    up = st.file_uploader("फोटो छान्नुहोस्", type=["jpg", "jpeg", "png"])

photo = cam or up

if photo:
    image_bytes = photo.getvalue()
    st.image(image_bytes, caption="तपाईंको फोटो", use_container_width=True)

    with st.spinner("जाँच गर्दैछु..."):
        results = predict(image_bytes)

    top_label, top_conf = results[0]

    if top_conf < CONFIDENCE_MIN:
        st.warning("म पक्का हुन सकिनँ। कृपया एउटै पातको नजिकबाट, राम्रो उज्यालोमा फेरि फोटो खिच्नुहोस्।")

    info = KB.get(top_label)
    if info:
        st.subheader(f"सम्भावित रोग: {info['name_ne']}")
        st.progress(top_conf, text=f"विश्वसनीयता: {top_conf * 100:.0f}%")
        st.markdown("**लक्षण**")
        st.write(info["symptoms_ne"])
        st.markdown("**के गर्ने?**")
        for step in info["actions_ne"]:
            st.write(f"• {step}")
    else:
        st.subheader(f"सम्भावित रोग: {top_label}")
        st.progress(top_conf, text=f"विश्वसनीयता: {top_conf * 100:.0f}%")
        st.info("यो जानकारी AI ले बनाएको हो।")
        st.write(gemini_nepali_explanation(top_label))

    with st.expander("अन्य सम्भावनाहरू"):
        for label, conf in results[1:]:
            name = KB.get(label, {}).get("name_ne", label)
            st.write(f"{name} — {conf * 100:.0f}%")

    st.caption("⚠️ यो सहयोगी उपकरण हो। औषधि प्रयोग गर्नुअघि नजिकको कृषि सेवा केन्द्र वा प्राविधिकसँग सल्लाह लिनुहोस्।")
