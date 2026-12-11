import os
import pymupdf
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL_ID = "gemini-3.8-flash"

SYSTEM_PROMPT = """You are ResearchPilot AI, a rigorous academic literature synthesis assistant.
You will receive the full text of multiple research papers, tagged with exact source filenames and page numbers in the format:
[SOURCE: filename.pdf | PAGE: X]

Rules:
1. Base every statement strictly on the provided paper texts. Do not invent findings or citations.
2. Every claim, comparison, methodology detail, or piece of evidence MUST include an inline citation in the exact format: (filename.pdf, p. X) or (filename.pdf, pp. X–Y).
3. If papers do not contain enough information to answer a point, explicitly state what is missing.
4. Be structured, concise, and academic."""


def extract_papers_with_pages(uploaded_files) -> tuple[str, list[dict]]:
    """Extracts text from uploaded PDFs while preserving exact page numbers."""
    compiled_sections = []
    stats = []

    for uploaded_file in uploaded_files:
        file_bytes = uploaded_file.getvalue()
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        page_count = len(doc)
        extracted_pages = 0

        paper_chunks = [f"=== START OF PAPER: {uploaded_file.name} (Total Pages: {page_count}) ==="]
        for page_idx, page in enumerate(doc, start=1):
            text = page.get_text("text", sort=True).strip()
            if text:
                extracted_pages += 1
                paper_chunks.append(f"[SOURCE: {uploaded_file.name} | PAGE: {page_idx}]\n{text}")
        paper_chunks.append(f"=== END OF PAPER: {uploaded_file.name} ===")

        compiled_sections.append("\n\n".join(paper_chunks))
        stats.append({
            "filename": uploaded_file.name,
            "total_pages": page_count,
            "text_pages": extracted_pages,
        })
        doc.close()

    return "\n\n".join(compiled_sections), stats


def run_gemini_analysis(client: genai.Client, prompt: str) -> str:
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
        ),
    )
    return response.text or "No response generated."


# --- Streamlit UI ---
st.set_page_config(page_title="ResearchPilot AI", page_icon="📑", layout="wide")
st.title("📑 ResearchPilot AI")
st.caption("Upload multiple research PDFs to synthesize findings, spot contradictions, map methodologies, and verify page-level evidence.")

with st.sidebar:
    st.header("1. Configuration")
    api_key = os.getenv("GEMINI_API_KEY", "")
    user_key = st.text_input("Gemini API Key", value=api_key, type="password", help="Loaded from .env automatically if present.")

    st.header("2. Upload Papers")
    uploaded_files = st.file_uploader(
        "Select PDF research papers",
        type=["pdf"],
        accept_multiple_files=True,
    )

if not user_key:
    st.warning("Enter your Gemini API key in the sidebar (or add `GEMINI_API_KEY` to your `.env` file) to begin.")
    st.stop()

if not uploaded_files:
    st.info("Upload two or more PDF research papers in the left sidebar to start analyzing.")
    st.stop()

client = genai.Client(api_key=user_key)

# Cache parsed PDF text in session_state so re-runs don't re-parse files
file_signature = tuple((f.name, f.size) for f in uploaded_files)
if st.session_state.get("file_signature") != file_signature:
    with st.spinner("Extracting text and page numbers from PDFs..."):
        corpus_text, paper_stats = extract_papers_with_pages(uploaded_files)
        st.session_state["file_signature"] = file_signature
        st.session_state["corpus_text"] = corpus_text
        st.session_state["paper_stats"] = paper_stats
        st.session_state.pop("synthesis_report", None)

corpus_text = st.session_state["corpus_text"]
paper_stats = st.session_state["paper_stats"]

with st.expander("Loaded Papers Overview", expanded=False):
    for item in paper_stats:
        st.write(f"- **{item['filename']}** — {item['text_pages']}/{item['total_pages']} pages extracted")
        if item["text_pages"] == 0:
            st.error(f"`{item['filename']}` appears to be a scanned image PDF without selectable text.")

tab1, tab2 = st.tabs(["📊 Cross-Paper Synthesis", "🔍 Evidence & Page Verifier"])

with tab1:
    if st.button("Analyze All Papers", type="primary"):
        synthesis_prompt = f"""Analyze the following research papers and produce a structured literature synthesis with these exact four sections:

## 1. Common Findings Across Papers
Identify key conclusions, trends, and empirical results supported by multiple papers. Cite every paper and page number.

## 2. Disagreements & Contradictions
Identify where papers conflict in results, interpretations, assumptions, or conclusions. Contrast their positions side by side with exact page citations.

## 3. Methodologies Used
Compare the datasets, experimental setups, models, sample sizes, or analytical frameworks used in each paper, with page citations.

## 4. Research Gaps & Open Questions
Summarize limitations acknowledged by the authors and unresolved gaps across the combined set of papers, with page citations.

---
PAPERS CORPUS:
{corpus_text}"""

        with st.spinner("Synthesizing findings across papers..."):
            st.session_state["synthesis_report"] = run_gemini_analysis(client, synthesis_prompt)

    if "synthesis_report" in st.session_state:
        st.markdown(st.session_state["synthesis_report"])
        st.download_button(
            label="Download Report (.md)",
            data=st.session_state["synthesis_report"],
            file_name="researchpilot_synthesis.md",
            mime="text/markdown",
        )

with tab2:
    claim = st.text_area(
        "Enter a conclusion, hypothesis, or question to verify against the papers:",
        placeholder="e.g., Does transformer scaling improve few-shot reasoning more than instruction tuning?",
    )
    if st.button("Find Evidence with Page References") and claim.strip():
        evidence_prompt = f"""Evaluate the following conclusion/claim against the provided research papers:
CLAIM: "{claim.strip()}"

Provide:
1. **Verdict:** Supported, Contradicted, Mixed, or Insufficient Evidence.
2. **Supporting Evidence:** Direct quotes or specific data points backing the claim, with exact `(filename.pdf, p. X)` citations.
3. **Contradicting or Nuancing Evidence:** Any counter-evidence, caveats, or boundary conditions in the papers, with exact `(filename.pdf, p. X)` citations.

---
PAPERS CORPUS:
{corpus_text}"""

        with st.spinner("Searching papers for page-level evidence..."):
            evidence_result = run_gemini_analysis(client, evidence_prompt)
        st.markdown(evidence_result)