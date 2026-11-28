"""
🌌 AstroVision Advanced
Galaxy Morphology Classifier + Research Assistant
Powered by Zoobot (fine-tuned on Galaxy10 DECals) and Google Gemini
"""

import os
import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import google.generativeai as genai
import PyPDF2

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="AstroVision Advanced",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #4B7BFF;
        color: white;
    }
    h1, h2, h3 {
        color: #4B7BFF;
    }
    .model-badge {
        background-color: #1E2A45;
        border-radius: 8px;
        padding: 8px 14px;
        font-size: 0.85em;
        color: #A0BFFF;
        display: inline-block;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# CLASS NAMES — must match train.py order
# ==========================================
CLASS_NAMES = ['Spiral Galaxy', 'Elliptical Galaxy', 'Edge-on Disk', 'Irregular Galaxy', 'Merger']

# ==========================================
# GEMINI — Auto-detect best available model
# ==========================================
@st.cache_resource
def get_valid_gemini_model(api_key):
    """
    Asks Google which Gemini models are available for this API key,
    then picks the best one. Avoids hardcoded model names that go stale.
    """
    try:
        genai.configure(api_key=api_key)
        models = list(genai.list_models())
        preferences = ["gemini-1.5-flash", "gemini-1.5-flash-001", "gemini-pro", "gemini-1.0-pro"]
        available = [
            m.name.replace("models/", "") for m in models
            if 'generateContent' in m.supported_generation_methods
        ]
        for pref in preferences:
            if pref in available:
                return pref
        return available[0] if available else None
    except Exception:
        return None

# Check secrets for API key
active_key = st.secrets.get("GEMINI_API_KEY", None)
valid_model_name = get_valid_gemini_model(active_key) if active_key else None

if active_key and valid_model_name:
    api_status = f"✅ Gemini Connected ({valid_model_name})"
elif active_key:
    api_status = "⚠️ Key found, but no Gemini models available"
else:
    api_status = "⚠️ GEMINI_API_KEY missing from Streamlit Secrets"


# ==========================================
# ZOOBOT — Load fine-tuned model
# ==========================================
CHECKPOINT_PATH = 'model/zoobot_finetuned.ckpt'
HF_REPO = 'zev-walker/astrovision-advanced'
HF_FILENAME = 'zoobot_finetuned.ckpt'

@st.cache_resource
def load_zoobot_model():
    from zoobot.pytorch.training import finetune
    from huggingface_hub import hf_hub_download

    if not os.path.exists(CHECKPOINT_PATH):
        os.makedirs('model', exist_ok=True)
        with st.spinner('Downloading model from Hugging Face...'):
            hf_hub_download(
                repo_id=HF_REPO,
                filename=HF_FILENAME,
                local_dir='model'
            )

    model = finetune.FinetuneableZoobotClassifier.load_from_checkpoint(
        CHECKPOINT_PATH
    )
    model.eval()
    return model

def get_image_transform():
    """
    Same normalization used during training in train.py.
    It's critical these match — wrong normalization = wrong predictions.
    """
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

def classify_galaxy(image, model):
    """
    Runs one galaxy image through the fine-tuned Zoobot model.
    Returns a dict: { class_name: probability } for all 5 classes.
    """
    transform = get_image_transform()

    # .convert('RGB') handles greyscale or RGBA uploads safely
    # .unsqueeze(0) adds a batch dimension: shape (224,224,3) → (1,224,224,3)
    img_tensor = transform(image.convert('RGB')).unsqueeze(0)

    with torch.no_grad():   # no gradient tracking needed during inference
        logits = model(img_tensor)   # raw scores, one per class
        probs  = torch.softmax(logits, dim=1).numpy()[0]   # convert to probabilities

    return {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}


# ==========================================
# PDF PROCESSING
# ==========================================
def extract_text_from_pdf(pdf_file):
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text


# ==========================================
# MAIN APP
# ==========================================
def main():
    st.title("🌌 AstroVision Advanced")
    st.markdown("### Fine-tuned Galaxy Morphology Classifier + Research Assistant")

    # --- SIDEBAR ---
    st.sidebar.header("⚙️ Status")
    st.sidebar.text(api_status)

    # Show which model is loaded
    model_loaded = os.path.exists(CHECKPOINT_PATH)
    if model_loaded:
        st.sidebar.success("🔭 Zoobot model: Ready")
    else:
        st.sidebar.error("🔭 Zoobot model: Not found\nRun train.py first.")

    page = st.sidebar.radio(
        "Select Module:",
        ["🔭 Galaxy Classifier (Zoobot)", "📄 Research Assistant (Gemini)"]
    )

    # ----------------------------------------
    # MODULE 1 — GALAXY CLASSIFIER
    # ----------------------------------------
    if page == "🔭 Galaxy Classifier (Zoobot)":
        st.header("Galaxy Morphology Classifier")

        st.markdown("""
        <div class='model-badge'>
        🧠 Model: Zoobot (ConvNeXT Nano) — Fine-tuned on Galaxy10 DECals · 17,736 labeled galaxies
        </div>
        """, unsafe_allow_html=True)

        st.info(
            "Upload a galaxy image to classify it into one of 5 morphological types. "
            "This model was fine-tuned on real Galaxy Zoo volunteer labels — not zero-shot text matching."
        )

        # Load model (cached)
        zoobot_model = load_zoobot_model()

        if zoobot_model is None:
            st.error(
                "⚠️ Model weights not found at `model/zoobot_finetuned.ckpt`. "
                "Please run `python train.py` first to fine-tune and save the model."
            )
            return

        uploaded_file = st.file_uploader(
            "Upload a Galaxy Image",
            type=['jpg', 'jpeg', 'png']
        )

        if uploaded_file:
            image = Image.open(uploaded_file)
            col1, col2 = st.columns([1, 1])

            with col1:
                st.image(image, caption="Uploaded Galaxy", use_column_width=True)

            with col2:
                if st.button("🔍 Classify Galaxy"):
                    with st.spinner("Running Zoobot inference..."):
                        predictions = classify_galaxy(image, zoobot_model)

                    # Sort by confidence, highest first
                    sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
                    top_class, top_score = sorted_preds[0]

                    st.success(f"**Classification: {top_class}**")
                    st.metric("Confidence", f"{top_score * 100:.2f}%")
                    st.markdown("**All class probabilities:**")
                    st.bar_chart(predictions)

    # ----------------------------------------
    # MODULE 2 — RESEARCH ASSISTANT
    # ----------------------------------------
    elif page == "📄 Research Assistant (Gemini)":
        st.header("Astronomy Research Paper Analysis")

        st.markdown("""
        <div class='model-badge'>
        💬 Model: Google Gemini — LLM-powered PDF Q&A and Summarization
        </div>
        """, unsafe_allow_html=True)

        uploaded_pdf = st.file_uploader("Upload a Research Paper (PDF)", type=['pdf'])

        if uploaded_pdf:
            if not valid_model_name:
                st.error("Cannot analyze. Gemini API key missing or no valid models available.")
                return

            with st.spinner("Extracting text from PDF..."):
                pdf_text = extract_text_from_pdf(uploaded_pdf)
                st.success(f"Loaded paper — {len(pdf_text.split())} words extracted.")

            tab1, tab2 = st.tabs(["📝 Summarization", "💬 Q&A"])

            with tab1:
                detail_level = st.select_slider(
                    "Summary Detail Level",
                    options=["Brief Abstract", "Key Findings", "Comprehensive Analysis"]
                )
                if st.button("Generate Summary"):
                    with st.spinner(f"Summarizing with {valid_model_name}..."):
                        try:
                            gemini = genai.GenerativeModel(valid_model_name)
                            prompt = (
                                f"You are an expert astrophysicist. Summarize this research paper.\n"
                                f"Detail level: {detail_level}\n\n"
                                f"Paper text:\n{pdf_text[:50000]}"
                            )
                            response = gemini.generate_content(prompt)
                            st.markdown(response.text)
                        except Exception as e:
                            st.error(f"Gemini error: {e}")

            with tab2:
                question = st.text_input("Ask a question about the paper:")
                if st.button("Get Answer") and question:
                    with st.spinner("Consulting the paper..."):
                        try:
                            gemini = genai.GenerativeModel(valid_model_name)
                            prompt = (
                                f"Based strictly on the following research paper, answer this question:\n"
                                f"Question: {question}\n\n"
                                f"Paper text:\n{pdf_text[:50000]}"
                            )
                            response = gemini.generate_content(prompt)
                            st.write(response.text)
                        except Exception as e:
                            st.error(f"Gemini error: {e}")


if __name__ == "__main__":
    main()
