import os
import logging
import warnings
import tempfile

# Suppress noisy transformers lazy-module __path__ deprecation messages.
# These use Python's logging system, not warnings — so we silence the logger.
logging.getLogger("transformers").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=r".*Accessing `__path__`.*")

import streamlit as st
from dotenv import load_dotenv

from ingestion.loader import load_multiple_pdfs
from ingestion.splitter import split_documents
from ingestion.embeddings import load_embedding_model
from ingestion.vectordb import create_vectorstore

from retrieval.retriever import create_retriever

from llm.model import answer_question, load_model_router
from llm.prompt import load_prompt


from generation.notes_gen import generate_notes_content, build_notes_pdf
from generation.quiz_gen import generate_quiz_content, build_quiz_pdf
from generation.flashcards_gen import generate_flashcards_content, build_flashcards_pdf

load_dotenv()

import base64

def inject_custom_js():
    js = """
    <script>
    const parentDoc = window.parent.document;
    function initCopyButtons() {
        const btns = parentDoc.querySelectorAll('.my-copy-btn:not(.listening)');
        btns.forEach(btn => {
            btn.classList.add('listening');
            btn.onclick = function() {
                const b64 = this.getAttribute('data-text-b64');
                const text = decodeURIComponent(escape(window.atob(b64)));
                const oldHtml = this.innerHTML;
                
                const showSuccess = () => {
                    this.innerHTML = "✅";
                    setTimeout(() => { this.innerHTML = oldHtml; }, 2000);
                };

                const fallbackCopy = (txt) => {
                    const textArea = parentDoc.createElement("textarea");
                    textArea.value = txt;
                    textArea.style.position = "fixed";
                    parentDoc.body.appendChild(textArea);
                    textArea.select();
                    try {
                        parentDoc.execCommand('copy');
                        showSuccess();
                    } catch (err) {
                        console.error('Fallback copy failed', err);
                    }
                    parentDoc.body.removeChild(textArea);
                };

                if (navigator.clipboard && window.isSecureContext) {
                    navigator.clipboard.writeText(text).then(showSuccess).catch(() => fallbackCopy(text));
                } else {
                    fallbackCopy(text);
                }
            };
        });
    }
    setInterval(initCopyButtons, 1000);
    </script>
    """
    st.html(js)

def get_copy_btn_html(text_to_copy: str) -> str:
    text_b64 = base64.b64encode(text_to_copy.encode('utf-8')).decode('utf-8')
    return f"""<div class="my-copy-btn" data-text-b64="{text_b64}" title="Copy text" style="position: absolute; right: 12px; top: 12px; cursor: pointer; color: #9b9b9b; background: rgba(30,30,30,0.6); border-radius: 4px; padding: 4px; display: flex; align-items: center; justify-content: center; z-index: 10; transition: color 0.2s;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg></div>"""

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
 page_title="MindFolio",
 page_icon="📖",
 layout="wide",
 initial_sidebar_state="auto",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
 :root {
  --mf-ink: #f6f1e8;
  --mf-muted: #c2bcb1;
  --mf-line: #47433e;
  --mf-panel: #282623;
  --mf-orange: #ffb780;
 }
 .stApp { font-family: "Segoe UI", system-ui, sans-serif; }
 .block-container { max-width: 62rem; padding-inline: clamp(1rem, 4vw, 3rem); }
 .hero-header {
  display: flex; justify-content: space-between; align-items: center; gap: 1rem;
  padding: clamp(1.2rem, 4vw, 3rem) 0; margin-bottom: .8rem;
  border-bottom: 1px solid var(--mf-line);
 }
 .hero-header h1 {
  margin: 0; padding: 0; color: var(--mf-ink);
  font: 650 clamp(3.4rem, 8vw, 6rem)/1.02 "Segoe UI", sans-serif;
  letter-spacing: -.075em;
 }
 .hero-header p { max-width: 37ch; margin: .75rem 0 0; color: var(--mf-muted); line-height: 1.55; }
 .folio-art { width: 13rem; height: 8rem; position: relative; flex: none; }
 .folio-art i {
  position: absolute; width: 5.2rem; height: 6.8rem; top: .5rem;
  border-radius: .42rem; border: 2px solid #1b1917; box-shadow: .22rem .25rem 0 #10100f;
 }
 .folio-art i:nth-child(1) {
  background: repeating-linear-gradient(45deg,#cba9eb 0 6px,#a885cb 6px 8px);
  left: 1.3rem; transform: rotate(-23deg);
 }
 .folio-art i:nth-child(2) {
  background: radial-gradient(circle at 50% 45%,#e9f4bc 0 24%,transparent 25%),#a7bf99;
  left: 4rem; transform: rotate(-4deg);
 }
 .folio-art i:nth-child(3) {
  background: #ffb780; left: 6.8rem; transform: rotate(13deg);
 }
 .folio-art i:nth-child(3)::after {
  content: ""; position: absolute; inset: 29% 20%;
  background: repeating-linear-gradient(to bottom,#6b3925 0 3px,transparent 3px 10px);
 }
 .st-key-upload_card { background: var(--mf-panel); border-color: var(--mf-line); padding: clamp(1rem,3vw,1.8rem); }
 [data-testid="stFileUploaderDropzone"] { border: 1px dashed #81796c; border-radius: .8rem; background: #201f1c; }
 [data-testid="stFileUploaderDropzone"]:focus-within { outline: 2px solid var(--mf-orange); outline-offset: 2px; }
 [data-testid="stBaseButton-primary"]:not(:disabled) { background: var(--mf-orange); color: #281b13; border-color: var(--mf-orange); font-weight: 650; }
 [data-testid="stRadio"] [role="radiogroup"] { gap: .5rem; flex-wrap: wrap; }
 [data-testid="stRadio"] label:has(input) { padding: .3rem .75rem; border: 1px solid var(--mf-line); border-radius: 2rem; }
 [data-testid="stRadio"] label:has(input:checked) { border-color: var(--mf-orange); background: #382b22; }
 .stat-card, .gen-success, .gen-tab-header { padding: 1.2rem; background: var(--mf-panel); border: 1px solid var(--mf-line); border-radius: .8rem; }
 .stat-number { color: var(--mf-orange); font-size: 1.65rem; font-weight: 650; }
 .stat-label, .gen-tab-header p { color: var(--mf-muted); }
 .gen-tab-header, .gen-success { margin-block: .5rem 1rem; }
 .gen-tab-header h2, .gen-success h3 { margin: 0; padding: 0; }
 .gen-tab-header p, .gen-success p { margin: .45rem 0 0; }
 .file-chip, .source-badge { display: inline-block; background: #39352f; color: #e2dacc; border-radius: .4rem; padding: .22rem .55rem; margin: .15rem; overflow-wrap: anywhere; }
 .user-bubble, .assistant-bubble { padding: 1rem 3rem 1rem 1rem; line-height: 1.6; overflow-wrap: anywhere; }
 .user-bubble { background: #39312c; border-radius: .9rem; max-width: 84%; margin-left: auto; }
 .processing-box { color: var(--mf-orange); padding: .8rem; }
 @media (max-width: 42rem) {
  .hero-header { align-items: flex-start; }
  .folio-art { transform: scale(.56); transform-origin: top right; width: 7.7rem; margin-left: -2rem; }
  .folio-art i:nth-child(1) { left: -4rem; }
  .folio-art i:nth-child(2) { left: -1.3rem; }
  .folio-art i:nth-child(3) { left: 1.5rem; }
 }
 @media (max-width: 30rem) { .folio-art { display: none; } }

 /* Hide Streamlit Cloud badges and Deploy/Fork buttons safely */
 [data-testid="stDeployButton"] {display: none !important;}
 [data-testid="manage-app-button"] {display: none !important;}
 [data-testid="host-badge"] {display: none !important;}
 [data-testid="viewerBadge"] {display: none !important;}
 [class*="viewerBadge"] {display: none !important;}
 iframe[src*="badge"] {display: none !important;}
 #manage-app-button {display: none !important;}
 #viewerBadge {display: none !important;}

</style>
""", unsafe_allow_html=True)

# ── Session State Initialization ─────────────────────────────────────────────
defaults = {
 "messages": [],
 "vectorstore": None,
 "retriever": None,
 "processed_files": [],
 "total_chunks": 0,
 "total_pages": 0,
 "embedding_model": None,
 "model_router": None,
 "prompt": None,
 "generated_notes_pdf": None,
 "generated_quiz_pdf": None,
 "generated_flashcards_pdf": None,
 "active_tab": "chat",
 "uploader_key": 0,
}
for key, val in defaults.items():
 if key not in st.session_state:
  st.session_state[key] = val

# ── Hero Header ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
 <div>
 <h1>MindFolio</h1>
 <p>Bring your PDFs. Ask questions, make notes, and practice what you’ve learned.</p>
 </div>
 <div class="folio-art" aria-hidden="true"><i></i><i></i><i></i></div>
</div>
""", unsafe_allow_html=True)
inject_custom_js()

# Keep the study workflow in the main column on both desktop and mobile.
has_documents = bool(st.session_state.processed_files)
if has_documents:
 views = {"chat": "Chat", "notes": "Study notes", "quiz": "Quiz", "flashcards": "Flashcards"}
 if st.session_state.pop("return_to_chat", False):
  st.session_state.study_view = "chat"
 st.session_state.active_tab = st.radio(
  "Study tools", list(views), format_func=views.get, horizontal=True,
  key="study_view",
 )

upload_panel = st.expander("Replace documents", expanded=False) if has_documents else st.container(border=True, key="upload_card")
with upload_panel:
 if not has_documents:
  st.subheader("What are you studying?")
 uploaded_files = st.file_uploader(
  "PDF documents", type=["pdf"], accept_multiple_files=True,
  key=f"pdf_uploader_{st.session_state.uploader_key}",
 )
 process_btn = st.button(
  "Replace workspace" if has_documents else "Create study workspace",
  disabled=not uploaded_files, type="primary",
 )
 if has_documents:
  st.caption("Replacing documents starts a fresh chat and clears generated materials.")

if has_documents:
 with st.sidebar:
  st.header("Workspace details")
  # ── Stats Section ──
  if st.session_state.processed_files:
   st.markdown("---")
   st.markdown("## Knowledge Base")
   col1, col2 = st.columns(2)
   with col1:
    st.markdown(
     f'<div class="stat-card"><div class="stat-number">{len(st.session_state.processed_files)}</div><div class="stat-label">Documents</div></div>',
     unsafe_allow_html=True,
    )
   with col2:
    st.markdown(
     f'<div class="stat-card"><div class="stat-number">{st.session_state.total_pages}</div><div class="stat-label">Pages</div></div>',
     unsafe_allow_html=True,
    )
   st.markdown("")
   col3, col4 = st.columns(2)
   with col3:
    st.markdown(
     f'<div class="stat-card"><div class="stat-number">{st.session_state.total_chunks}</div><div class="stat-label">Chunks</div></div>',
     unsafe_allow_html=True,
    )
   with col4:
    st.markdown(
     f'<div class="stat-card"><div class="stat-number">{len(st.session_state.messages) // 2}</div><div class="stat-label">Queries</div></div>',
     unsafe_allow_html=True,
    )

   st.markdown("---")
   st.markdown("### Loaded Files")
   for fname in st.session_state.processed_files:
    st.markdown(
     f'<div class="file-chip"> {fname}</div>',
     unsafe_allow_html=True,
    )

  # ── Downloads Section ──
  has_downloads = any([
   st.session_state.generated_notes_pdf,
   st.session_state.generated_quiz_pdf,
   st.session_state.generated_flashcards_pdf,
  ])
  if has_downloads:
   st.markdown("---")
   st.markdown("## Downloads")
   if st.session_state.generated_notes_pdf:
    st.download_button(
     " Download Notes PDF",
     data=st.session_state.generated_notes_pdf,
     file_name="study_notes.pdf",
     mime="application/pdf",
     use_container_width=True,
    )
   if st.session_state.generated_quiz_pdf:
    st.download_button(
     " Download MCQ Quiz PDF",
     data=st.session_state.generated_quiz_pdf,
     file_name="mcq_quiz.pdf",
     mime="application/pdf",
     use_container_width=True,
    )
   if st.session_state.generated_flashcards_pdf:
    st.download_button(
     " Download Flashcards PDF",
     data=st.session_state.generated_flashcards_pdf,
     file_name="flashcards.pdf",
     mime="application/pdf",
     use_container_width=True,
    )

  st.markdown("---")
  reset_col1, reset_col2 = st.columns(2)
  with reset_col1:
   if st.button(" Clear Chat", use_container_width=True):
    st.session_state.messages = []
    st.session_state.return_to_chat = True
    st.rerun()
  with reset_col2:
   if st.button(" Reset All", use_container_width=True):
    new_uploader_key = st.session_state.get("uploader_key", 0) + 1
    for key in list(st.session_state.keys()):
     del st.session_state[key]
    st.session_state["uploader_key"] = new_uploader_key
    st.rerun()


# ── Process Documents ────────────────────────────────────────────────────────
if process_btn and uploaded_files:
 with st.spinner(""):
  st.markdown(
   '<div class="processing-box"> Processing your documents... This may take a moment.</div>',
   unsafe_allow_html=True,
  )

  progress = st.progress(0, text="Initializing...")

  # Step 1: Save uploaded files to temp directory
  progress.progress(10, text=" Saving uploaded files...")
  temp_dir = tempfile.mkdtemp()
  pdf_paths = []
  for uf in uploaded_files:
   path = os.path.join(temp_dir, uf.name)
   with open(path, "wb") as f:
    f.write(uf.getbuffer())
   pdf_paths.append(path)

  # Step 2: Load PDFs
  progress.progress(25, text=" Reading PDFs...")
  all_docs = load_multiple_pdfs(pdf_paths)
  total_pages = len(all_docs)

  # Step 3: Split into chunks
  progress.progress(45, text=" Splitting into chunks...")
  chunks = split_documents(all_docs)

  # Step 4: Load embedding model (cache it)
  progress.progress(60, text=" Loading embedding model...")
  if st.session_state.embedding_model is None:
   st.session_state.embedding_model = load_embedding_model()

  # Step 5: Create vector store
  progress.progress(75, text=" Building vector store...")
  st.session_state.vectorstore = create_vectorstore(
   chunks, st.session_state.embedding_model
  )

  # Step 6: Load routed model clients (cache them)
  progress.progress(85, text=" Loading AI router...")
  if st.session_state.model_router is None:
   st.session_state.model_router = load_model_router()
  if st.session_state.prompt is None:
   st.session_state.prompt = load_prompt()

  # Step 7: Create retriever
  progress.progress(92, text=" Setting up retriever...")
  st.session_state.retriever = create_retriever(
   st.session_state.vectorstore,
   st.session_state.model_router
  )

  # Done
  progress.progress(100, text=" Ready!")
  st.session_state.processed_files = [uf.name for uf in uploaded_files]
  st.session_state.total_chunks = len(chunks)
  st.session_state.total_pages = total_pages
  st.session_state.messages = []
  # Clear previous generations
  st.session_state.generated_notes_pdf = None
  st.session_state.generated_quiz_pdf = None
  st.session_state.generated_flashcards_pdf = None
  st.session_state.return_to_chat = True

  st.rerun()


# ── Handle Generation Buttons ────────────────────────────────────────────────
def _run_generation(gen_type, content_fn, build_fn, session_key):
 """Shared generation logic for notes/report/flashcards."""
 st.session_state.active_tab = gen_type

 with st.spinner(""):
  # Generation progress
  progress = st.progress(0, text=f"Starting {gen_type} generation...")

  # Step 1: Generate content via LLM
  progress.progress(20, text=f" AI is analyzing your documents for {gen_type}...")
  content_data = content_fn(
   st.session_state.model_router,
   st.session_state.retriever
  )

  # Step 2: Build PDF
  progress.progress(80, text=f" Building {gen_type} PDF...")
  pdf_buffer = build_fn(content_data)

  # Step 3: Store result
  progress.progress(100, text=" Done!")
  st.session_state[session_key] = pdf_buffer.getvalue()

 return content_data




# ── Main Content Area ────────────────────────────────────────────────────────

if not st.session_state.processed_files:
 # ── Empty State ──
 pass

else:
 # ── Main Content Area Views ──
 
 # ════════════════════════════════════════════════════════════════
 # VIEW: Chat
 # ════════════════════════════════════════════════════════════════
 if st.session_state.active_tab == "chat":
  # Display chat messages
  for msg in st.session_state.messages:
   if msg["role"] == "user":
    st.markdown(
     f'<div class="user-bubble" style="position: relative;">{msg["content"]}\n\n{get_copy_btn_html(msg["content"])}</div>',
     unsafe_allow_html=True,
    )
   else:
    html_content = f'<div class="assistant-bubble" style="position: relative;">{msg["content"]}\n\n'
    if "sources" in msg and msg["sources"]:
     sources_html = " ".join([f'<span class="source-badge">{s}</span>' for s in msg["sources"]])
     html_content += f'<div style="margin-top: 1rem; color: #9b9b9b; font-size: 0.85rem;">Sources: {sources_html}</div>'
    html_content += f'{get_copy_btn_html(msg["content"])}</div>'
    
    st.markdown(html_content, unsafe_allow_html=True)

  # Chat input
  if query := st.chat_input("Ask a question about your documents..."):
   chat_history_list = st.session_state.messages.copy()
   chat_history_str = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in chat_history_list[-4:]])

   st.session_state.messages.append({"role": "user", "content": query})
   
   st.markdown(
    f'<div class="user-bubble" style="position: relative;">{query}\n\n{get_copy_btn_html(query)}</div>',
    unsafe_allow_html=True,
   )

   with st.spinner("🔎 Searching across your documents..."):
    from concurrent.futures import ThreadPoolExecutor
    from llm.prompt import load_history_summarizer_prompt

    # Extract objects from session state to avoid Thread context issues
    current_retriever = st.session_state.retriever
    current_router = st.session_state.model_router

    def get_docs():
        return current_retriever.invoke(query, chat_history=chat_history_str)

    def get_history_summary():
        if chat_history_list and len(chat_history_list) > 0:
            history_str = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in chat_history_list[-6:]])
            summarizer_prompt = load_history_summarizer_prompt()
            return current_router.complete(
                "history_summarization",
                [{"role": "user", "content": summarizer_prompt.format(chat_history=history_str)}]
            )
        return "None"

    with ThreadPoolExecutor(max_workers=2) as executor:
        future_docs = executor.submit(get_docs)
        future_summary = executor.submit(get_history_summary)
        
        context_docs = future_docs.result()
        history_summary = future_summary.result()

    context = "\n".join([doc.page_content for doc in context_docs])
    sources = list(set(
     os.path.basename(doc.metadata.get("source_file", doc.metadata.get("source", "Unknown")))
     for doc in context_docs
    ))
    response = answer_question(
     st.session_state.model_router,
     st.session_state.prompt,
     query,
     context,
     history_summary=history_summary
    )
    
    if response.get("is_internet_search"):
     sources = ["Web Search"]
    elif response.get("is_conversational"):
     sources = []
     
    st.session_state.messages.append(
     {
      "role": "assistant",
      "content": response["answer"],
      "sources": sources,
      "verification": {
       "hallucination_score": response.get("hallucination_score"),
       "reason": response.get("reason", ""),
      },
     }
    )

   st.rerun()

 # ════════════════════════════════════════════════════════════════
 # VIEW: Notes
 # ════════════════════════════════════════════════════════════════
 elif st.session_state.active_tab == "notes":
  st.markdown("""
  <div class="gen-tab-header">
   <h2> AI Study Notes</h2>
   <p>Automatically extract and organize key concepts, definitions, and summaries from your PDFs</p>
  </div>
  """, unsafe_allow_html=True)

  if st.session_state.generated_notes_pdf:
   st.markdown("""
   <div class="gen-success">
    <h3> Notes Generated Successfully!</h3>
    <p>Your study notes PDF is ready. Download it from the sidebar.</p>
   </div>
   """, unsafe_allow_html=True)

   st.download_button(
    " Download Study Notes PDF",
    data=st.session_state.generated_notes_pdf,
    file_name="study_notes.pdf",
    mime="application/pdf",
    use_container_width=True,
    type="primary",
   )
  else:
   st.markdown("")
   col_n = st.columns([1, 2, 1])[1]
   with col_n:
    st.markdown("""
    <div style="text-align: center; padding: 2rem; color: var(--mf-muted); border: 1px dashed var(--mf-line); border-radius: 12px;">
     <div style="font-size: 3rem; margin-bottom: 0.5rem;"></div>
     <p style="color: var(--mf-muted); margin-bottom: 1.5rem;">Generate AI study notes from your documents.</p>
    """, unsafe_allow_html=True)
    
    if st.button(" Generate Study Notes", use_container_width=True, type="primary", key="main_notes_btn"):
     _run_generation(
      "notes",
      generate_notes_content,
      build_notes_pdf,
      "generated_notes_pdf",
     )
     st.rerun()
     
    st.markdown("""
     <p style="color: var(--mf-muted); font-size: 0.82rem; margin-top: 1rem;">
      Includes: Key concepts • Definitions • Summary points • Important formulas
     </p>
    </div>
    """, unsafe_allow_html=True)

 # ════════════════════════════════════════════════════════════════
 # VIEW: Quiz
 # ════════════════════════════════════════════════════════════════
 elif st.session_state.active_tab == "quiz":
  st.markdown("""
  <div class="gen-tab-header">
   <h2> MCQ Practice Quiz</h2>
   <p>Generate a structured multiple-choice quiz to test your knowledge</p>
  </div>
  """, unsafe_allow_html=True)

  if st.session_state.generated_quiz_pdf:
   st.markdown("""
   <div class="gen-success">
    <h3> Quiz Generated Successfully!</h3>
    <p>Your practice quiz PDF is ready. Download it from the sidebar.</p>
   </div>
   """, unsafe_allow_html=True)

   st.download_button(
    " Download MCQ Quiz PDF",
    data=st.session_state.generated_quiz_pdf,
    file_name="mcq_quiz.pdf",
    mime="application/pdf",
    use_container_width=True,
    type="primary",
   )
  else:
   st.markdown("")
   col_r = st.columns([1, 2, 1])[1]
   with col_r:
    st.markdown("""
    <div style="text-align: center; padding: 2rem; color: var(--mf-muted); border: 1px dashed var(--mf-line); border-radius: 12px;">
     <div style="font-size: 3rem; margin-bottom: 0.5rem;"></div>
     <p style="color: var(--mf-muted); margin-bottom: 1.5rem;">Generate an interactive MCQ practice quiz from your documents.</p>
    """, unsafe_allow_html=True)
    
    if st.button(" Generate Practice Quiz", use_container_width=True, type="primary", key="main_quiz_btn"):
     _run_generation(
      "quiz",
      generate_quiz_content,
      build_quiz_pdf,
      "generated_quiz_pdf",
     )
     st.rerun()
     
    st.markdown("""
     <p style="color: var(--mf-muted); font-size: 0.82rem; margin-top: 1rem;">
      Includes: 15-25 Questions • 4 Options per Question • Detailed Answer Key
     </p>
    </div>
    """, unsafe_allow_html=True)

 # ════════════════════════════════════════════════════════════════
 # VIEW: Flashcards
 # ════════════════════════════════════════════════════════════════
 elif st.session_state.active_tab == "flashcards":
  st.markdown("""
  <div class="gen-tab-header">
   <h2> Study Flashcards</h2>
   <p>Generate question-answer flashcards for effective revision and self-testing</p>
  </div>
  """, unsafe_allow_html=True)

  if st.session_state.generated_flashcards_pdf:
   st.markdown("""
   <div class="gen-success">
    <h3> Flashcards Generated Successfully!</h3>
    <p>Your flashcards PDF is ready. Download it from the sidebar.</p>
   </div>
   """, unsafe_allow_html=True)

   st.download_button(
    " Download Flashcards PDF",
    data=st.session_state.generated_flashcards_pdf,
    file_name="flashcards.pdf",
    mime="application/pdf",
    use_container_width=True,
    type="primary",
   )
  else:
   st.markdown("")
   col_f = st.columns([1, 2, 1])[1]
   with col_f:
    st.markdown("""
    <div style="text-align: center; padding: 2rem; color: var(--mf-muted); border: 1px dashed var(--mf-line); border-radius: 12px;">
     <div style="font-size: 3rem; margin-bottom: 0.5rem;"></div>
     <p style="color: var(--mf-muted); margin-bottom: 1.5rem;">Generate interactive study flashcards from your documents.</p>
    """, unsafe_allow_html=True)
    
    if st.button(" Generate Flashcards", use_container_width=True, type="primary", key="main_flash_btn"):
     _run_generation(
      "flashcards",
      generate_flashcards_content,
      build_flashcards_pdf,
      "generated_flashcards_pdf",
     )
     st.rerun()
     
    st.markdown("""
     <p style="color: var(--mf-muted); font-size: 0.82rem; margin-top: 1rem;">
      Includes: 8-15 Q&A cards • Factual recall • Conceptual understanding • Color-coded
     </p>
    </div>
    """, unsafe_allow_html=True)
