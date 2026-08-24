import streamlit as st
import joblib
import fitz  # PyMuPDF
import docx
import io
import warnings
import pandas as pd

# Suppress sklearn unpickling version warnings
warnings.filterwarnings("ignore")

# Set Page Config
st.set_page_config(
    page_title="AI Resume Category Classifier",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Design Aesthetics
st.markdown("""
<style>
    /* Gradient Header */
    .main-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366F1 0%, #A855F7 50%, #EC4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #94A3B8;
        margin-bottom: 2rem;
    }

    /* Metric Card Style */
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(10px);
    }
    
    .predicted-badge {
        display: inline-block;
        background: linear-gradient(135deg, #10B981 0%, #059669 100%);
        color: white;
        font-size: 1.5rem;
        font-weight: 700;
        padding: 8px 20px;
        border-radius: 30px;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.4);
        margin: 10px 0;
    }
    
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #6366F1, #A855F7);
    }
</style>
""", unsafe_allow_html=True)

# Load the Trained Model Pipeline
@st.cache_resource
def load_classifier_model():
    try:
        model = joblib.load("resume_classifier.joblib")
        return model
    except Exception as e:
        st.error(f"Error loading classifier model: {e}")
        return None

# Text Extraction Utilities
def extract_text_from_pdf(file_bytes):
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text() + "\n"
    return text.strip()

def extract_text_from_docx(file_bytes):
    doc = docx.Document(io.BytesIO(file_bytes))
    text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
    return text.strip()

def main():
    # Sidebar
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=70)
        st.title("Resume AI Engine")
        st.markdown("Automated Resume Classification powered by Machine Learning.")
        st.divider()
        
        st.subheader("Supported Formats")
        st.markdown("- **PDF** (`.pdf`)\n- **Word** (`.docx`)\n- **Text** (`.txt`) / Plain Text")
        
        st.divider()
        st.caption("Model: Scikit-Learn TF-IDF + Logistic Regression")
        st.caption("Categories supported: 24 Domains")

    # Main Header
    st.markdown('<div class="main-title">📄 AI Resume Category Classifier</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Upload a candidate resume or paste text to instantly predict the professional domain.</div>', unsafe_allow_html=True)

    model = load_classifier_model()
    if model is None:
        st.error("Failed to initialize model. Ensure `resume_classifier.joblib` exists in the app folder.")
        return

    # Tabs for Upload vs Paste
    tab1, tab2 = st.tabs(["📤 Upload Resume File", "✍️ Paste Resume Text"])
    
    resume_text = ""
    file_name = ""

    with tab1:
        uploaded_file = st.file_uploader("Choose a PDF, DOCX, or TXT file", type=["pdf", "docx", "txt"])
        if uploaded_file is not None:
            file_name = uploaded_file.name
            file_bytes = uploaded_file.read()
            try:
                if uploaded_file.type == "application/pdf" or file_name.endswith(".pdf"):
                    resume_text = extract_text_from_pdf(file_bytes)
                elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document" or file_name.endswith(".docx"):
                    resume_text = extract_text_from_docx(file_bytes)
                else:
                    resume_text = file_bytes.decode("utf-8", errors="ignore")
                
                st.success(f"File **{file_name}** loaded successfully! ({len(resume_text)} characters extracted)")
            except Exception as e:
                st.error(f"Error parsing file: {e}")

    with tab2:
        pasted_text = st.text_area("Paste Resume Text Here", height=250, placeholder="Paste complete resume content including summary, experience, and skills...")
        if pasted_text.strip():
            resume_text = pasted_text.strip()
            file_name = "Pasted Text Input"

    if resume_text:
        st.divider()
        col1, col2 = st.columns([1.2, 1], gap="large")

        with col1:
            st.subheader("🎯 Classification Result")
            with st.spinner("Analyzing resume content..."):
                # Predict
                prediction = model.predict([resume_text])[0]
                
                # Probabilities
                if hasattr(model, "predict_proba"):
                    probas = model.predict_proba([resume_text])[0]
                    classes = model.classes_
                    top_idx = probas.argmax()
                    confidence = probas[top_idx] * 100
                else:
                    confidence = None

            st.markdown("##### Predicted Domain / Role:")
            st.markdown(f'<div class="predicted-badge">{prediction}</div>', unsafe_allow_html=True)
            
            if confidence is not None:
                st.metric("Model Confidence Score", f"{confidence:.2f}%")
                st.progress(float(confidence / 100))

            st.divider()
            
            # Show top probabilities chart
            if hasattr(model, "predict_proba"):
                st.subheader("📊 Category Probabilities Breakdown")
                df_prob = pd.DataFrame({
                    "Category": classes,
                    "Probability (%)": probas * 100
                }).sort_values(by="Probability (%)", ascending=False).head(8)
                
                st.dataframe(
                    df_prob,
                    column_config={
                        "Category": "Job Category",
                        "Probability (%)": st.column_config.ProgressColumn(
                            "Confidence",
                            format="%.2f%%",
                            min_value=0,
                            max_value=100,
                        ),
                    },
                    hide_index=True,
                    use_container_width=True
                )

        with col2:
            st.subheader("📝 Extracted Resume Preview & Stats")
            
            word_count = len(resume_text.split())
            char_count = len(resume_text)
            
            m1, m2 = st.columns(2)
            m1.metric("Word Count", f"{word_count:,}")
            m2.metric("Character Count", f"{char_count:,}")
            
            with st.expander("Show Raw Extracted Text", expanded=True):
                st.text_area("Resume Text", value=resume_text, height=350, disabled=True)

if __name__ == "__main__":
    main()
