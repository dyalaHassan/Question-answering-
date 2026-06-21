# ─────────────────────────────────────────────
# STREAMLIT INTERFACE FOR ARABIC NLP APPLICATION
# ─────────────────────────────────────────────

import os
import re
import shutil
import torch
import joblib
import streamlit as st

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification
)

from deep_translator import GoogleTranslator


# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Arabic NLP Application",
    page_icon="🤖",
    layout="centered"
)

st.title("Arabic NLP Application")
st.write("Arabic Question Answering, Classification, and Translation")
st.info("The interface loaded successfully. Models will load after pressing the button.")


# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────

QA_MODEL_PATH = "best_qwen_qa_model"
CLASSIFICATION_MODEL_PATH = "best_arabert_classification_model"
LABEL_ENCODER_PATH = "label_encoder.pkl"

QWEN_BASE_TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"


# ─────────────────────────────────────────────
# AUTO-FIX FILE NAMES
# ─────────────────────────────────────────────

def fix_qwen_file_names():
    """
    If files were downloaded as config (1).json etc.,
    copy them to the names Hugging Face expects.
    """

    if not os.path.isdir(QA_MODEL_PATH):
        return

    rename_map = {
        "config (1).json": "config.json",
        "model (1).safetensors": "model.safetensors",
        "tokenizer_config (1).json": "tokenizer_config.json"
    }

    for old_name, new_name in rename_map.items():
        old_path = os.path.join(QA_MODEL_PATH, old_name)
        new_path = os.path.join(QA_MODEL_PATH, new_name)

        if os.path.isfile(old_path) and not os.path.isfile(new_path):
            shutil.copy(old_path, new_path)


fix_qwen_file_names()


# ─────────────────────────────────────────────
# FILE CHECK
# ─────────────────────────────────────────────

def check_required_files():
    missing = []

    if not os.path.isdir(QA_MODEL_PATH):
        missing.append(QA_MODEL_PATH)

    if not os.path.isdir(CLASSIFICATION_MODEL_PATH):
        missing.append(CLASSIFICATION_MODEL_PATH)

    if not os.path.isfile(LABEL_ENCODER_PATH):
        missing.append(LABEL_ENCODER_PATH)

    qwen_required = [
        "config.json",
        "model.safetensors",
        "tokenizer_config.json"
    ]

    arabert_required = [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json"
    ]

    if os.path.isdir(QA_MODEL_PATH):
        for file_name in qwen_required:
            file_path = os.path.join(QA_MODEL_PATH, file_name)
            if not os.path.isfile(file_path):
                missing.append(file_path)

    if os.path.isdir(CLASSIFICATION_MODEL_PATH):
        for file_name in arabert_required:
            file_path = os.path.join(CLASSIFICATION_MODEL_PATH, file_name)
            if not os.path.isfile(file_path):
                missing.append(file_path)

    return missing


missing_files = check_required_files()

if missing_files:
    st.error("Missing or wrongly named files.")
    st.write("Fix these first:")
    for item in missing_files:
        st.code(item)
    st.stop()


# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────

def normalize_arabic_word(text):
    """
    Same normalization used during training.
    """

    text = str(text)

    # Remove tashkeel / Arabic diacritics
    text = re.sub(r"[\u0617-\u061A\u064B-\u0652]", "", text)

    # Remove tatweel
    text = text.replace("ـ", "")

    # Normalize Alef
    text = re.sub("[إأآا]", "ا", text)

    # Normalize Ya
    text = re.sub("ى", "ي", text)

    # Normalize Ta Marbuta
    text = re.sub("ة", "ه", text)

    # Remove punctuation
    text = re.sub(r"[؟،؛:؛,.!؟\"'()\[\]{}\-_/\\]", " ", text)

    # Keep Arabic and English letters only
    text = re.sub(r"[^ء-يa-zA-Z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ─────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────

@st.cache_resource
def load_models():
    """
    Load Qwen QA model, AraBERT classification model, and label encoder.
    """

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ─────────────────────────────────────────
    # Load Qwen tokenizer
    # Try local first. If local tokenizer is incomplete, load original tokenizer.
    # This is NOT using an API model. It only loads tokenizer files.
    # ─────────────────────────────────────────

    try:
        qwen_tokenizer = AutoTokenizer.from_pretrained(
            QA_MODEL_PATH,
            local_files_only=True,
            trust_remote_code=True
        )

        test_tokens = qwen_tokenizer(
            "اختبار",
            return_tensors="pt",
            padding=False
        )["input_ids"]

        if test_tokens.shape[1] == 0:
            raise ValueError("Local tokenizer returned zero tokens.")

    except Exception:
        st.warning(
            "Local Qwen tokenizer is incomplete. "
            "Loading tokenizer from original Qwen model files."
        )

        qwen_tokenizer = AutoTokenizer.from_pretrained(
            QWEN_BASE_TOKENIZER,
            trust_remote_code=True
        )

    if qwen_tokenizer.pad_token is None:
        qwen_tokenizer.pad_token = qwen_tokenizer.eos_token

    # ─────────────────────────────────────────
    # Load saved Qwen model weights locally
    # ─────────────────────────────────────────

    qwen_model = AutoModelForCausalLM.from_pretrained(
        QA_MODEL_PATH,
        local_files_only=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=True
    )

    qwen_model.to(device)
    qwen_model.eval()

    # ─────────────────────────────────────────
    # Load AraBERT classifier locally
    # ─────────────────────────────────────────

    arabert_tokenizer = AutoTokenizer.from_pretrained(
        CLASSIFICATION_MODEL_PATH,
        local_files_only=True
    )

    arabert_model = AutoModelForSequenceClassification.from_pretrained(
        CLASSIFICATION_MODEL_PATH,
        local_files_only=True
    )

    arabert_model.to(device)
    arabert_model.eval()

    # ─────────────────────────────────────────
    # Load label encoder
    # ─────────────────────────────────────────

    label_encoder = joblib.load(LABEL_ENCODER_PATH)

    return (
        device,
        qwen_tokenizer,
        qwen_model,
        arabert_tokenizer,
        arabert_model,
        label_encoder
    )


# ─────────────────────────────────────────────
# QWEN QA FUNCTION
# ─────────────────────────────────────────────

def generate_arabic_answer(question, qwen_tokenizer, qwen_model, device):
    processed_question = normalize_arabic_word(question)

    if processed_question.strip() == "":
        processed_question = str(question).strip()

    prompt = (
        "السؤال: " + processed_question + "\n"
        "الإجابة:"
    )

    inputs = qwen_tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        padding=False,
        max_length=128
    )

    if inputs["input_ids"].shape[1] == 0:
        raise ValueError(
            "Qwen tokenizer produced zero tokens. "
            "Your local tokenizer files are incomplete."
        )

    inputs = inputs.to(device)

    with torch.no_grad():
        output_ids = qwen_model.generate(
            **inputs,
            max_new_tokens=40,
            do_sample=False,
            pad_token_id=qwen_tokenizer.pad_token_id,
            eos_token_id=qwen_tokenizer.eos_token_id
        )

    generated_text = qwen_tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    )

    if "الإجابة:" in generated_text:
        answer = generated_text.split("الإجابة:")[-1].strip()
    else:
        answer = generated_text.strip()

    return answer


# ─────────────────────────────────────────────
# ARABERT CLASSIFICATION FUNCTION
# ─────────────────────────────────────────────

def classify_question_answer(
    question,
    answer,
    arabert_tokenizer,
    arabert_model,
    label_encoder,
    device
):
    processed_question = normalize_arabic_word(question)
    processed_answer = normalize_arabic_word(answer)

    classification_text = processed_question + " " + processed_answer

    inputs = arabert_tokenizer(
        classification_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = arabert_model(**inputs)

    predicted_id = torch.argmax(outputs.logits, dim=1).item()

    predicted_category = label_encoder.inverse_transform([predicted_id])[0]

    return predicted_category


# ─────────────────────────────────────────────
# TRANSLATION API
# ─────────────────────────────────────────────

def translate_ar_to_en(text):
    try:
        translator = GoogleTranslator(source="ar", target="en")

        text = str(text)

        if text.strip() == "":
            return ""

        return translator.translate(text)

    except Exception as e:
        return "Translation failed: " + str(e)


# ─────────────────────────────────────────────
# STREAMLIT INTERFACE
# ─────────────────────────────────────────────

st.subheader("Enter Arabic Question")

user_question = st.text_area(
    "Arabic Question:",
    height=120,
    placeholder="مثال: ما اهميه التعليم؟"
)

process_button = st.button("Process Question")

if process_button:

    if user_question.strip() == "":
        st.warning("Please enter an Arabic question first.")

    else:
        try:
            with st.spinner("Loading saved local models..."):
                (
                    device,
                    qwen_tokenizer,
                    qwen_model,
                    arabert_tokenizer,
                    arabert_model,
                    label_encoder
                ) = load_models()

            st.write("Models loaded on:", device)

            with st.spinner("Generating Arabic answer using Qwen..."):
                generated_answer = generate_arabic_answer(
                    user_question,
                    qwen_tokenizer,
                    qwen_model,
                    device
                )

            with st.spinner("Classifying using AraBERT..."):
                predicted_category = classify_question_answer(
                    user_question,
                    generated_answer,
                    arabert_tokenizer,
                    arabert_model,
                    label_encoder,
                    device
                )

            with st.spinner("Translating outputs..."):
                translated_question = translate_ar_to_en(user_question)
                translated_answer = translate_ar_to_en(generated_answer)
                translated_category = translate_ar_to_en(predicted_category)

            st.success("Processing completed.")

            st.subheader("Arabic Outputs")

            st.write("**Original Question:**")
            st.write(user_question)

            st.write("**Generated Answer:**")
            st.write(generated_answer)

            st.write("**Predicted Category:**")
            st.write(predicted_category)

            st.subheader("Translated Output")

            st.write("**Translated Question:**")
            st.write(translated_question)

            st.write("**Translated Answer:**")
            st.write(translated_answer)

            st.write("**Translated Category:**")
            st.write(translated_category)

        except Exception as e:
            st.error("An error occurred.")
            st.exception(e)