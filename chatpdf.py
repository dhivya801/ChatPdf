import os
import tempfile
import chromadb
import uuid
import json
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Page config
st.set_page_config(page_title="ChatPDF AI Workspace", page_icon="📄", layout="wide")

# Custom CSS styling for premium look & feel (Premium Ocean Blue Theme)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    /* App-wide Styling */
    .stApp {
        font-family: 'Outfit', sans-serif !important;
        background-color: #020B2D !important; /* Background */
        color: #D6E6FF !important; /* Secondary Text */
    }
    
    /* Base text colors & contrast overrides */
    p, span, li, label {
        color: #D6E6FF !important; /* Secondary Text */
        opacity: 1.0 !important; /* Ensure opacity is never below 0.8 */
    }
    
    strong {
        color: #FFFFFF !important; /* Primary Text for bold elements */
    }
    
    /* Titles */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif !important;
        color: #FFFFFF !important; /* Primary Text for Headings */
        font-weight: 700 !important;
    }
    
    h1 {
        background: linear-gradient(135deg, #00D4FF, #38BDF8, #67E8F9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.6rem !important;
        margin-bottom: 10px !important;
        font-weight: 800 !important;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #020B2D !important; /* Match Background */
        border-right: 1.5px solid #1E4FA3 !important; /* Border Color */
    }
    
    /* Sidebar sections titles */
    section[data-testid="stSidebar"] h3, 
    section[data-testid="stSidebar"] h4 {
        color: #FFFFFF !important;
        border-bottom: 1px solid #1E4FA3;
        padding-bottom: 8px;
        margin-top: 15px !important;
    }
    
    /* Sidebar widget labels */
    section[data-testid="stSidebar"] label[data-testid="stWidgetLabel"] p {
        color: #D6E6FF !important; /* Secondary Text */
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }
    
    /* Ensure checkbox text in sidebar wraps and is legible */
    section[data-testid="stSidebar"] [data-testid="stCheckbox"] label p {
        font-size: 0.85rem !important;
        word-break: break-word !important;
        overflow-wrap: break-word !important;
        white-space: normal !important;
        line-height: 1.3 !important;
        color: #D6E6FF !important;
    }
    
    /* Styled container cards for checkboxes in sidebar */
    section[data-testid="stSidebar"] div[data-testid="element-container"]:has(div.stCheckbox) {
        background-color: #061B4D !important; /* Secondary Background */
        border: 1px solid #1E4FA3 !important; /* Border Color */
        border-radius: 10px !important;
        padding: 4px 10px !important;
        margin-bottom: 6px !important;
    }
    
    /* Custom Card container */
    .glass-card {
        background: rgba(10, 37, 95, 0.75) !important; /* Card Background with transparency */
        border: 1.5px solid #1E4FA3 !important; /* Border Color */
        border-radius: 20px !important; /* 20px Rounded corners */
        padding: 20px !important;
        margin-bottom: 15px !important;
        box-shadow: 0 8px 32px 0 rgba(0, 212, 255, 0.15) !important; /* Subtle cyan shadow */
        backdrop-filter: blur(20px) !important; /* Glassmorphic blur */
        -webkit-backdrop-filter: blur(20px) !important;
    }
    
    /* File list styling */
    .file-item {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 8px 12px;
        background: #0A255F !important; /* Card Background */
        border: 1px solid #1E4FA3 !important; /* Border Color */
        border-radius: 8px;
        margin-bottom: 8px;
    }
    
    /* Stat counters */
    .stat-container {
        display: flex;
        justify-content: space-between;
        gap: 12px;
        margin-bottom: 20px;
    }
    .stat-box {
        flex: 1;
        background: rgba(10, 37, 95, 0.7) !important; /* Card Background */
        border: 1.5px solid #1E4FA3 !important; /* Border Color */
        border-radius: 20px !important; /* 20px Rounded corners */
        padding: 14px !important;
        text-align: center;
        box-shadow: 0 8px 32px 0 rgba(0, 212, 255, 0.1) !important;
        backdrop-filter: blur(20px) !important;
        transition: all 0.3s ease;
    }
    .stat-box:hover {
        border-color: #00D4FF !important; /* Primary Accent glow on hover */
        box-shadow: 0 8px 32px 0 rgba(0, 212, 255, 0.25) !important;
    }
    .stat-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #00D4FF !important; /* Primary Accent */
        margin-bottom: 2px;
    }
    .stat-label {
        font-size: 0.75rem;
        color: #9BB8E8 !important; /* Muted Text */
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
    }
    
    /* Chat message card customization */
    div[data-testid="stChatMessage"] {
        background-color: rgba(10, 37, 95, 0.6) !important; /* Card Background */
        border: 1.5px solid #1E4FA3 !important; /* Border Color */
        border-radius: 16px !important;
        padding: 16px 20px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2) !important;
        backdrop-filter: blur(20px) !important;
    }
    
    /* User chat bubble override */
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatar"] > div > span:contains("👤")) {
        background-color: rgba(10, 37, 95, 0.85) !important;
        border: 1.5px solid #00D4FF !important; /* Primary Accent glow */
        box-shadow: 0 8px 32px 0 rgba(0, 212, 255, 0.1) !important;
    }
    
    /* Word wrapping and contrast inside chat messages */
    div[data-testid="stChatMessageContent"] p,
    div[data-testid="stChatMessageContent"] li,
    div[data-testid="stChatMessageContent"] span {
        word-break: break-word !important;
        overflow-wrap: break-word !important;
        color: #D6E6FF !important; /* Secondary Text */
        font-size: 1rem !important;
        line-height: 1.6 !important;
    }
    
    div[data-testid="stChatMessageContent"] strong {
        color: #FFFFFF !important; /* White bold text */
    }
    
    div[data-testid="stChatMessageContent"] h1,
    div[data-testid="stChatMessageContent"] h2,
    div[data-testid="stChatMessageContent"] h3,
    div[data-testid="stChatMessageContent"] h4 {
        color: #00D4FF !important; /* Accent text for headers */
        margin-top: 10px !important;
        margin-bottom: 8px !important;
    }
    
    /* Citation Block styling */
    .citation-container {
        background-color: #061B4D !important; /* Secondary Background */
        border-left: 3px solid #00D4FF !important; /* Primary Accent */
        border: 1px solid #1E4FA3;
        border-left-width: 4px;
        padding: 12px 16px !important;
        border-radius: 0 10px 10px 0 !important;
        margin: 10px 0 !important;
        word-break: break-word !important;
        overflow-wrap: break-word !important;
    }
    
    /* Styled Buttons override */
    div.stButton > button {
        border-radius: 10px !important;
        font-weight: 700 !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    
    /* Primary buttons (Index / Action) */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #00D4FF, #0284C7) !important; /* Gradient button */
        border: none !important;
        color: #FFFFFF !important; /* White text */
        box-shadow: 0 4px 14px 0 rgba(0, 212, 255, 0.3) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #38BDF8, #0284C7) !important;
        box-shadow: 0 6px 20px 0 rgba(0, 212, 255, 0.5) !important;
        transform: scale(1.03) !important; /* Smooth scaling hover */
        color: #FFFFFF !important;
    }
    
    /* Secondary buttons (Clear, Export, Suggestions) */
    div.stButton > button[kind="secondary"] {
        background-color: #0A255F !important; /* Card Background */
        border: 1.5px solid #1E4FA3 !important; /* Border Color */
        color: #D6E6FF !important; /* Secondary Text */
    }
    div.stButton > button[kind="secondary"]:hover {
        border-color: #00D4FF !important; /* Primary Accent glow */
        color: #67E8F9 !important; /* Hover Accent */
        background-color: #061B4D !important; /* Secondary Background */
        box-shadow: 0 0 15px rgba(0, 212, 255, 0.25) !important;
        transform: scale(1.02) !important;
    }
    
    /* Tabs Container and Tab List styling */
    div[data-testid="stTabs"] {
        background-color: transparent !important;
    }
    div[data-testid="stTabs"] button {
        color: #9BB8E8 !important; /* Inactive Tab */
        background-color: transparent !important;
        border: none !important;
        border-bottom: 2.5px solid transparent !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        padding: 10px 20px !important;
        transition: all 0.3s ease !important;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #FFFFFF !important; /* Active text */
        border-bottom: 2.5px solid #00D4FF !important; /* Cyan underline */
        text-shadow: 0 0 10px rgba(0, 212, 255, 0.3) !important;
    }
    div[data-testid="stTabs"] button:hover {
        color: #67E8F9 !important; /* Hover state bright cyan */
        text-shadow: 0 0 12px rgba(103, 232, 249, 0.6) !important;
    }
    
    /* Chat Input Bar */
    div[data-testid="stChatInput"] {
        background-color: transparent !important;
        border: none !important;
        padding-bottom: 20px !important;
    }
    div[data-testid="stChatInput"] textarea {
        background-color: #0A255F !important; /* Dark glass background */
        color: #FFFFFF !important; /* White text input */
        border: 1.5px solid #1E4FA3 !important; /* Border Color */
        border-radius: 12px !important;
        font-size: 1rem !important;
        padding: 12px !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3) !important;
        transition: all 0.3s ease !important;
    }
    div[data-testid="stChatInput"] textarea:focus {
        border-color: #00D4FF !important; /* Cyan border glow */
        box-shadow: 0 0 15px rgba(0, 212, 255, 0.4) !important;
    }
    div[data-testid="stChatInput"] button {
        background-color: transparent !important;
        color: #00D4FF !important; /* Cyan send button */
        border: none !important;
        transition: all 0.2s ease !important;
    }
    div[data-testid="stChatInput"] button:hover {
        color: #67E8F9 !important; /* Hover accent */
        transform: scale(1.15) !important;
    }
    
    /* File Uploader styling */
    div[data-testid="stFileUploader"] {
        background: rgba(10, 37, 95, 0.65) !important; /* Card Background */
        border: 1.5px solid #1E4FA3 !important; /* Border Color */
        border-radius: 16px !important;
        padding: 15px !important;
        box-shadow: 0 8px 32px 0 rgba(0, 212, 255, 0.05) !important;
        backdrop-filter: blur(20px) !important;
        transition: all 0.3s ease !important;
    }
    div[data-testid="stFileUploader"]:hover {
        border-color: #00D4FF !important; /* Glowing cyan border */
        box-shadow: 0 8px 32px 0 rgba(0, 212, 255, 0.25) !important;
    }
    div[data-testid="stFileUploader"] section {
        background-color: rgba(6, 27, 77, 0.5) !important;
        border: 1px dashed #1E4FA3 !important;
    }
    div[data-testid="stFileUploader"] p, 
    div[data-testid="stFileUploader"] span, 
    div[data-testid="stFileUploader"] small {
        color: #9BB8E8 !important; /* Muted Text color for instructions */
        font-weight: 500 !important;
    }
    
    /* Settings slider elements custom glow styling */
    div[data-testid="stSlider"] label p {
        color: #D6E6FF !important;
        font-weight: 600 !important;
    }
    div[data-testid="stSlider"] div[role="slider"] {
        background-color: #00D4FF !important; /* Glowing thumb */
    }
    div[data-testid="stSlider"] div[data-testid="stSliderTrack"] > div > div {
        background-color: #00D4FF !important; /* Track color */
    }
    
    /* Streamlit Alert message improvements */
    div[data-testid="stAlert"] {
        background-color: #061B4D !important; /* Secondary Background */
        border: 1.5px solid #1E4FA3 !important;
        border-radius: 12px !important;
    }
    div[data-testid="stAlert"] p {
        color: #D6E6FF !important; /* Secondary Text color */
        font-weight: 500 !important;
    }
    
    /* Notifications & Toasts styling */
    div[data-testid="stToast"] {
        background-color: #061B4D !important;
        border: 1.5px solid #00D4FF !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.2) !important;
    }
    
    /* Tag items */
    .tag-badge {
        display: inline-block;
        padding: 3px 10px;
        background: rgba(0, 212, 255, 0.12); /* Semi-transparent Accent */
        color: #38bdf8; /* Secondary Accent */
        border: 1px solid rgba(0, 212, 255, 0.35);
        border-radius: 12px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
        margin-bottom: 6px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "chroma_client" not in st.session_state:
    st.session_state.chroma_client = chromadb.Client()
if "collection_name" not in st.session_state:
    st.session_state.collection_name = f"chatpdf_{uuid.uuid4().hex[:12]}"
    st.session_state.collection = st.session_state.chroma_client.create_collection(
        name=st.session_state.collection_name
    )
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = {}  # filename -> {size, chunks_count, active}
if "file_insights" not in st.session_state:
    st.session_state.file_insights = {}  # filename -> {summary, topics, questions}
if "messages" not in st.session_state:
    st.session_state.messages = []
if "clicked_question" not in st.session_state:
    st.session_state.clicked_question = None

# Helpers for PDF Processing and LLM calls
def index_pdf(uploaded_file):
    uploaded_file.seek(0)
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        path = tmp.name
        
    try:
        loader = PyPDFLoader(path)
        pages = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
        chunks = text_splitter.split_documents(pages)
        
        ids = [f"{uploaded_file.name}_c{i}_{uuid.uuid4().hex[:6]}" for i in range(len(chunks))]
        documents = [c.page_content for c in chunks]
        metadatas = [{"source": uploaded_file.name, "page": c.metadata.get("page", 0) + 1} for c in chunks]
        
        st.session_state.collection.add(
            documents=documents,
            ids=ids,
            metadatas=metadatas
        )
        return len(chunks), chunks
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

def delete_pdf(filename):
    if st.session_state.collection:
        st.session_state.collection.delete(where={"source": filename})
    if filename in st.session_state.indexed_files:
        del st.session_state.indexed_files[filename]
    if filename in st.session_state.file_insights:
        del st.session_state.file_insights[filename]

def get_ai_insights(filename, chunks):
    sample_text = "\n\n".join([c.page_content for c in chunks[:5]])
    
    prompt = f"""
Analyze the following text sample from the document '{filename}'.
Provide a structured analysis in JSON format containing:
1. "summary": A concise 2-3 sentence executive summary of the document.
2. "topics": An array of 4-5 key terms or concepts discussed.
3. "suggested_questions": An array of 3 highly relevant and specific questions that someone reading this document might ask.

Provide ONLY the raw JSON object. Do not wrap it in markdown code blocks (such as ```json) or add extra text.

Text sample:
{sample_text}
"""
    try:
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a helpful document analysis assistant. Always reply with valid, raw JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
        )
        content = resp.choices[0].message.content.strip()
        
        if content.startswith("```"):
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines[-1].startswith("```"):
                lines = lines[:-1]
            content = "\n".join(lines).strip()
            
        data = json.loads(content)
        return {
            "summary": data.get("summary", "Summary not available."),
            "topics": data.get("topics", []),
            "questions": data.get("suggested_questions", [])
        }
    except Exception as e:
        return {
            "summary": "This document contains detailed information on topics of interest.",
            "topics": ["Analysis", "Reference Material", "Overview"],
            "questions": [
                "What is the main objective or topic discussed?",
                "Can you provide a summary of the key findings?",
                "What are the major sections or topics outlined?"
            ]
        }

def answer_question(collection, question, active_files, top_k=4):
    if not active_files:
        return "Please upload and enable at least one document in the workspace.", []
        
    if len(active_files) == 1:
        where_filter = {"source": active_files[0]}
    else:
        where_filter = {"$or": [{"source": f} for f in active_files]}
        
    res = collection.query(
        query_texts=[question],
        n_results=top_k,
        where=where_filter
    )
    
    chunks = res["documents"][0]
    metadatas = res["metadatas"][0]
    
    if not chunks:
        return "I couldn't find any relevant details in the selected documents to answer your question.", []
        
    context_parts = []
    citations = []
    for c, m in zip(chunks, metadatas):
        context_parts.append(f"[{m['source']} p{m['page']}] {c}")
        citations.append({
            "source": m["source"],
            "page": m["page"],
            "text": c
        })
        
    context = "\n\n".join(context_parts)
    
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": 
                "You are an expert assistant. Answer the user's question using ONLY the provided context. "
                "Cite your sources inside the text using format like '[filename p3]'. "
                "Be thorough, structured, and factual. If the answer cannot be found in the context, "
                "state clearly that the information is not present in the loaded documents. Do not assume or extrapolate."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0.1,
    )
    
    return resp.choices[0].message.content, citations


# --- Sidebar layout ---
with st.sidebar:
    st.markdown("### 🗂️ Document Workspace")
    
    uploaded_files = st.file_uploader("Upload PDF Documents", type="pdf", accept_multiple_files=True, label_visibility="collapsed")
    
    if uploaded_files:
        for file in uploaded_files:
            if file.name not in st.session_state.indexed_files:
                with st.spinner(f"Indexing {file.name}..."):
                    try:
                        chunks_count, chunks = index_pdf(file)
                        st.session_state.indexed_files[file.name] = {
                            "size": f"{file.size / 1024:.1f} KB",
                            "chunks": chunks_count,
                            "active": True
                        }
                        insights = get_ai_insights(file.name, chunks)
                        st.session_state.file_insights[file.name] = insights
                        st.toast(f"Successfully indexed {file.name}!", icon="✅")
                    except Exception as e:
                        st.error(f"Error processing {file.name}: {str(e)}")
                        
    st.markdown("#### 📂 Active Inventory")
    if not st.session_state.indexed_files:
        st.markdown(
            "<div class='glass-card' style='text-align: center; color: #9BB8E8; font-size: 0.85rem;'>"
            "No documents loaded. Drag & drop files above to start!"
            "</div>",
            unsafe_allow_html=True
        )
    else:
        for fname, info in list(st.session_state.indexed_files.items()):
            col_check, col_del = st.columns([6, 1])
            with col_check:
                is_active = st.checkbox(
                    f"{fname} ({info['size']})",
                    value=info["active"],
                    key=f"active_{fname}",
                    help=f"{info['chunks']} chunks indexed."
                )
                st.session_state.indexed_files[fname]["active"] = is_active
            with col_del:
                if st.button("🗑️", key=f"del_{fname}", help=f"Remove {fname} from workspace"):
                    delete_pdf(fname)
                    st.toast(f"Removed {fname}", icon="🗑️")
                    st.rerun()

    st.markdown("#### ⚙️ Retrieval Settings")
    retrieval_k = st.slider("Source Context Chunks (k)", min_value=2, max_value=10, value=4, step=1,
                            help="Number of document segments retrieved from ChromaDB to answer your query.")
    
    active_count = sum(1 for f in st.session_state.indexed_files.values() if f["active"])
    total_chunks = sum(f["chunks"] for f in st.session_state.indexed_files.values())
    
    st.markdown("---")
    st.markdown(f"""
    <div class='stat-container'>
        <div class='stat-box'>
            <div style='font-size: 1.8rem; margin-bottom: 4px;'>📂</div>
            <div class='stat-value'>{active_count}</div>
            <div class='stat-label'>Active Files</div>
        </div>
        <div class='stat-box'>
            <div style='font-size: 1.8rem; margin-bottom: 4px;'>🧩</div>
            <div class='stat-value'>{total_chunks}</div>
            <div class='stat-label'>Total Chunks</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# --- Main Workspace layout ---
st.markdown("<h1>📄 ChatPDF AI Workspace</h1>", unsafe_allow_html=True)
st.markdown("<p style='color: #9BB8E8; margin-top: -15px; margin-bottom: 25px; font-weight: 500;'>Analyze and chat with multiple PDF documents simultaneously using advanced semantic retrieval.</p>", unsafe_allow_html=True)

tab_chat, tab_insights = st.tabs(["💬 Interactive Chat", "📊 Document Summaries & Insights"])

# Tab 2: Document summaries and tags
with tab_insights:
    st.markdown("### 📊 Document Overview & Insights")
    active_files = [f for f, info in st.session_state.indexed_files.items() if info["active"]]
    
    if not active_files:
        st.info("Upload and activate documents in the sidebar to view automated summaries and key topics.")
    else:
        for fname in active_files:
            insights = st.session_state.file_insights.get(fname, {})
            if insights:
                st.markdown(f"""
                <div class="glass-card">
                    <h4 style="margin-top:0; color:#00D4FF;">📄 {fname}</h4>
                    <p style="font-size:0.95rem; line-height:1.6; color:#D6E6FF; margin-bottom:12px;">
                        <strong>Executive Summary:</strong><br>{insights.get('summary', '')}
                    </p>
                    <div style="margin-bottom: 12px;">
                        <strong>Key Concepts:</strong><br>
                        {"".join(f'<span class="tag-badge">{t}</span>' for t in insights.get('topics', []))}
                    </div>
                </div>
                """, unsafe_allow_html=True)

# Tab 1: Chat Workspace
with tab_chat:
    active_files = [f for f, info in st.session_state.indexed_files.items() if info["active"]]
    
    # Action Bar (Clear & Export)
    col_status, col_clear, col_export = st.columns([6, 2, 2])
    
    with col_status:
        if active_files:
            st.markdown(f"<span style='color: #00D4FF; font-size: 0.9rem; font-weight: 700;'>Currently querying across {len(active_files)} active document(s).</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span style='color: #FF6B6B; font-size: 0.9rem; font-weight: 700;'>No active documents selected.</span>", unsafe_allow_html=True)
            
    with col_clear:
        if st.button("🗑️ Clear Chat History", use_container_width=True, type="secondary"):
            st.session_state.messages = []
            st.toast("Chat history cleared!", icon="🧹")
            st.rerun()
            
    with col_export:
        chat_md = "# ChatPDF Conversation Log\n\n"
        for msg in st.session_state.messages:
            role_name = "User" if msg["role"] == "user" else "Assistant"
            chat_md += f"### {role_name}\n{msg['content']}\n\n"
            if "citations" in msg and msg["citations"]:
                chat_md += "**Sources Cited:**\n"
                for i, c in enumerate(msg["citations"]):
                    chat_md += f"{i+1}. {c['source']} (Page {c['page']})\n"
                chat_md += "\n"
                
        st.download_button(
            label="📥 Export Chat (Markdown)",
            data=chat_md,
            file_name="chat_history.md",
            mime="text/markdown",
            use_container_width=True,
            type="secondary"
        )
        
    st.markdown("---")

    # Empty State (When no messages exist)
    if len(st.session_state.messages) == 0:
        # Centered welcome illustration and message
        st.markdown("""
        <div style="text-align: center; margin-top: 15px; margin-bottom: 30px;">
            <div style="font-size: 4.2rem; margin-bottom: 8px;">🤖</div>
            <h3 style="color: #FFFFFF; font-weight: 700; margin: 0; font-size: 1.6rem;">Welcome to your AI PDF Workspace</h3>
            <p style="color: #9BB8E8; font-size: 1.05rem; margin-top: 6px; font-weight: 500;">Connect files, analyze details, and query contexts in a premium research vault.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Grid instructions & statistics
        col_inst, col_stats = st.columns(2)
        
        with col_inst:
            st.markdown("""
            <div class="glass-card" style="height: 100%;">
                <h4 style="color: #00D4FF; margin-top: 0; font-size: 1.15rem; font-weight: 700; display: flex; align-items: center; gap: 8px;">🛸 Quick Start Guide</h4>
                <ul style="color: #D6E6FF; padding-left: 20px; line-height: 1.8; font-size: 0.95rem; margin-bottom: 0;">
                    <li><strong>1. Upload PDFs:</strong> Drop documents in the sidebar uploader card.</li>
                    <li><strong>2. Configure Scope:</strong> Toggle checkboxes in your Active Inventory.</li>
                    <li><strong>3. Search Depth:</strong> Tune the retrieval chunk slider ($k$).</li>
                    <li><strong>4. Chat:</strong> Ask complex questions or select recommendations.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
        with col_stats:
            if st.session_state.indexed_files:
                st.markdown(f"""
                <div class="glass-card" style="height: 100%;">
                    <h4 style="color: #00D4FF; margin-top: 0; font-size: 1.15rem; font-weight: 700;">📊 Document Scope Details</h4>
                    <div style="color: #D6E6FF; line-height: 1.8; font-size: 0.95rem;">
                        <p style="margin: 0 0 6px 0;">⚡ <strong>Active Workspace Files:</strong> {active_count} of {len(st.session_state.indexed_files)}</p>
                        <p style="margin: 0 0 6px 0;">🧩 <strong>Total Segmented Chunks:</strong> {total_chunks} blocks</p>
                        <p style="margin: 0 0 6px 0;">⚙️ <strong>Current Retrieval Size (k):</strong> {retrieval_k} sources</p>
                        <p style="margin: 0 0 6px 0;">🔑 <strong>Database Vault Hash:</strong> <code>{st.session_state.collection_name.replace('chatpdf_', '')}</code></p>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="glass-card" style="height: 100%; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center; color: #9BB8E8; padding: 25px;">
                    <div style="font-size: 2.2rem; margin-bottom: 8px;">📂</div>
                    <p style="margin: 0; font-size: 0.92rem; font-weight: 600; line-height: 1.4;">No documents loaded. Upload a PDF in the sidebar to activate workspace insights and details.</p>
                </div>
                """, unsafe_allow_html=True)
                
    # Display chat log
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "citations" in msg and msg["citations"]:
                with st.expander("🔍 View Retrieved Sources"):
                    for idx, cit in enumerate(msg["citations"]):
                        st.markdown(f"""
                        <div class="citation-container">
                            <strong style="color: #00D4FF;">[{idx+1}] {cit['source']} — Page {cit['page']}</strong>
                            <p style="margin-top: 6px; font-size: 0.92rem; font-style: italic; color: #D6E6FF; line-height: 1.5; margin-bottom: 0;">
                                "{cit['text']}"
                            </p>
                        </div>
                        """, unsafe_allow_html=True)

    # Render Clickable Suggested Questions pills
    suggested_list = []
    for f in active_files:
        if f in st.session_state.file_insights:
            suggested_list.extend(st.session_state.file_insights[f].get("questions", []))
            
    suggested_list = list(dict.fromkeys(suggested_list))[:3]
    
    if len(st.session_state.messages) == 0:
        if active_files:
            st.markdown("<p style='color:#D6E6FF; font-size:1.05rem; margin-top:30px; margin-bottom:10px; font-weight:700;'>💡 Suggested Questions:</p>", unsafe_allow_html=True)
            if suggested_list:
                cols = st.columns(len(suggested_list))
                for idx, q in enumerate(suggested_list):
                    with cols[idx]:
                        if st.button(q, key=f"sug_{idx}", use_container_width=True, type="secondary"):
                            st.session_state.clicked_question = q
                            st.rerun()
            else:
                generic_suggestions = [
                    "Can you generate an executive summary of these active files?",
                    "What are the major conclusions or statements outlined here?",
                    "Extract the key data insights and points from these documents."
                ]
                cols = st.columns(3)
                for idx, q in enumerate(generic_suggestions):
                    with cols[idx]:
                        if st.button(q, key=f"sug_gen_{idx}", use_container_width=True, type="secondary"):
                            st.session_state.clicked_question = q
                            st.rerun()
        else:
            st.markdown("<p style='color:#9BB8E8; font-size:0.95rem; margin-top:25px; text-align:center; font-weight: 600;'>⚠️ Please upload and activate a document in the sidebar to generate query suggestions.</p>", unsafe_allow_html=True)

    # Capture manual and button inputs
    user_query = None
    input_query = st.chat_input("Ask a question about your document workspace...")
    
    if input_query:
        user_query = input_query
    elif st.session_state.clicked_question:
        user_query = st.session_state.clicked_question
        st.session_state.clicked_question = None

    # Process query
    if user_query:
        if not active_files:
            st.warning("Please upload and enable at least one PDF in the workspace first.")
        else:
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)
                
            with st.chat_message("assistant"):
                with st.spinner("Analyzing context & generating response..."):
                    answer, citations = answer_question(
                        st.session_state.collection,
                        user_query,
                        active_files,
                        top_k=retrieval_k
                    )
                st.markdown(answer)
                
                if citations:
                    with st.expander("🔍 View Retrieved Sources"):
                        for idx, cit in enumerate(citations):
                            st.markdown(f"""
                            <div class="citation-container">
                                <strong style="color: #00D4FF;">[{idx+1}] {cit['source']} — Page {cit['page']}</strong>
                                <p style="margin-top: 6px; font-size: 0.92rem; font-style: italic; color: #D6E6FF; line-height: 1.5; margin-bottom: 0;">
                                    "{cit['text']}"
                                </p>
                            </div>
                            """, unsafe_allow_html=True)
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "citations": citations
                })
                st.rerun()