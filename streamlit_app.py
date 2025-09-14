import streamlit as st
import os
import tempfile
from typing import List, Optional

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from legal_agents_workflow import LegalAgentsWorkflow

# Page config
st.set_page_config(
    page_title="LegalEase AI - Legal Document Analysis",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f4e79;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }

    .sub-header {
        font-size: 1.5rem;
        color: #2e5984;
        margin-bottom: 1rem;
        border-bottom: 2px solid #e6f3ff;
        padding-bottom: 0.5rem;
    }

    .analysis-type-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }

    .agent-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #007acc;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        color: #212529;
    }

    .response-container {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border: 1px solid #dee2e6;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        color: #212529;
    }

    .sidebar-section {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
        border: 1px solid #dee2e6;
        color: #212529;
    }

    .success-message {
        background: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #c3e6cb;
        margin: 1rem 0;
    }

    .info-message {
        background: #cce7ff;
        color: #004085;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #bee5eb;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables."""
    if 'workflow' not in st.session_state:
        st.session_state.workflow = None
    if 'documents_loaded' not in st.session_state:
        st.session_state.documents_loaded = False
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'processing' not in st.session_state:
        st.session_state.processing = False
    if 'last_files' not in st.session_state:
        st.session_state.last_files = []
    if 'status_shown' not in st.session_state:
        st.session_state.status_shown = False

def load_documents_from_upload(uploaded_files) -> List[Document]:
    """Load documents from uploaded files."""
    documents = []

    with st.spinner("Processing uploaded documents..."):
        for uploaded_file in uploaded_files:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name

            try:
                # Load PDF
                loader = PyPDFLoader(tmp_file_path)
                docs = loader.load()

                # Add metadata
                for doc in docs:
                    doc.metadata['source'] = uploaded_file.name

                documents.extend(docs)

            finally:
                # Clean up temporary file
                os.unlink(tmp_file_path)

    # Split documents into chunks
    if documents:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        documents = splitter.split_documents(documents)

    return documents

def create_workflow(documents: Optional[List[Document]] = None) -> LegalAgentsWorkflow:
    """Create and return a LegalAgentsWorkflow instance."""
    with st.spinner("Initializing AI agents..."):
        workflow = LegalAgentsWorkflow(
            documents=documents,
            use_memory=True
        )
    return workflow

def process_message(prompt: str):
    """Process a message through the AI agents and update chat history."""
    # Add user message to chat history
    st.session_state.chat_history.append({"role": "user", "content": prompt})

    try:
        # Check if documents are loaded and add context
        if st.session_state.workflow.documents:
            enhanced_prompt = f"""Documents are available in the knowledge base for analysis.

User question: {prompt}

Please search the knowledge base using the document_retriever tool to find relevant information from the uploaded documents, then provide your analysis."""
        else:
            enhanced_prompt = prompt

        # Use regular analysis for better control
        result = st.session_state.workflow.analyze_document(enhanced_prompt)

        if "messages" in result and result["messages"]:
            # Get the last meaningful message from agents (not supervisor)
            agent_responses = []

            for message in result["messages"]:
                if hasattr(message, 'content') and message.content:
                    content = message.content.strip()

                    # Skip supervisor coordination messages
                    if not any(skip_phrase in content.lower() for skip_phrase in [
                        "i'm your legal team lead",
                        "how can i assist you today",
                        "please tell me what kind",
                        "i'll assign it to",
                        "hello again"
                    ]):
                        agent_responses.append(content)

            # Use the most substantial response
            if agent_responses:
                final_response = agent_responses[-1]  # Get the last (usually most complete) response

                # Add assistant response to chat history
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": final_response
                })
            else:
                warning_msg = "I'm ready to help with your legal questions! Please ask me something specific about contracts, legal research, risk assessment, or strategy."
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": warning_msg
                })
        else:
            error_msg = "No response received from the AI agents."
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": error_msg
            })

    except Exception as e:
        error_msg = f"Error: {str(e)}"
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": error_msg
        })


def display_agent_info():
    """Display information about the AI agents."""


    agents = [
        ("Legal Researcher", "🔍", "Finds cases, precedents, and legal research"),
        ("Contract Analyst", "📋", "Reviews contracts and identifies key terms"),
        ("Legal Strategist", "🎯", "Develops strategies and recommendations")
    ]

    for name, emoji, description in agents:
        st.markdown(f"""
        <div class="agent-card">
            <strong>{emoji} {name}</strong><br>
            <small>{description}</small>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

def main():
    # Initialize session state
    initialize_session_state()

    # Header
    st.markdown('<h1 class="main-header">⚖️ LegalEase AI</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666; margin-bottom: 2rem;">Intelligent Legal Document Analysis with AI Agents</p>', unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### 📁 Document Management")

        # File upload
        uploaded_files = st.file_uploader(
            "Upload PDF Documents",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload one or more PDF documents for analysis",
            key="pdf_uploader"
        )

        # Auto-initialize when files are uploaded
        if uploaded_files is not None and len(uploaded_files) > 0:
            # Check if we need to reinitialize (new files)
            current_files = [f.name for f in uploaded_files]
            if (st.session_state.workflow is None or
                st.session_state.last_files != current_files):

                with st.spinner("Processing PDFs and initializing legal agents..."):
                    try:
                        # Process uploaded PDFs
                        documents = load_documents_from_upload(uploaded_files)
                        st.session_state.workflow = create_workflow(documents)
                        st.session_state.documents_loaded = True
                        st.session_state.last_files = current_files
                        st.session_state.status_shown = False  # Reset status
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error processing documents: {e}")
                        st.session_state.workflow = None
                        st.session_state.documents_loaded = False
        else:
            # Clear workflow if no files uploaded
            if st.session_state.workflow is not None:
                st.session_state.workflow = None
                st.session_state.documents_loaded = False
                st.session_state.last_files = []
                st.session_state.status_shown = False

        st.markdown("---")

        # Display agent info
        display_agent_info()

        # Workflow status
        if st.session_state.workflow:
            st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
            st.markdown("### 🔄 Status")

            # Check document status
            doc_count = len(st.session_state.workflow.documents) if st.session_state.workflow.documents else 0

            if doc_count > 0:
                st.markdown(f"""
                <div class="success-message">
                    ✅ Workflow Active<br>
                    🤖 AI Agents Ready<br>
                    📄 {doc_count} Document Chunks Loaded
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="info-message">
                    ✅ Workflow Active<br>
                    🤖 AI Agents Ready<br>
                    📄 No Documents Loaded
                </div>
                """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # Main content
    if not st.session_state.workflow:
        # Welcome screen
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("""
            <div class="info-message" style="text-align: center; padding: 3rem;">
                <h3>🚀 Get Started</h3>
                <p>Upload PDF documents in the sidebar to begin your legal analysis.</p>
                <p>Our AI agents will automatically initialize and help you with contract review, legal research, risk assessment, and strategic planning.</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        # Chat interface
        st.markdown('<h2 class="sub-header">💬 Chat with Legal AI Agents</h2>', unsafe_allow_html=True)

        # Display chat history
        for chat in st.session_state.chat_history:
            with st.chat_message(chat["role"]):
                st.markdown(chat["content"])

        # Chat input
        if prompt := st.chat_input("Ask your legal question here..."):
            with st.spinner("AI agents are analyzing..."):
                process_message(prompt)
            st.rerun()

        # Quick action buttons
        st.markdown("---")
        st.markdown("### ⚡ Quick Actions")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            if st.button("📋 Contract Review"):
                if st.session_state.workflow.documents:
                    question = "Please review the uploaded contract and identify key terms, obligations, and potential issues."
                else:
                    question = "Please explain what to look for when reviewing a contract - key terms, obligations, and potential issues."
                with st.spinner("AI agents are analyzing..."):
                    process_message(question)
                st.rerun()

        with col2:
            if st.button("🔍 Legal Research"):
                if st.session_state.workflow.documents:
                    question = "Find relevant legal cases and precedents related to the uploaded document."
                else:
                    question = "How do I conduct effective legal research to find relevant cases and precedents?"
                with st.spinner("AI agents are analyzing..."):
                    process_message(question)
                st.rerun()

        with col3:
            if st.button("⚠️ Risk Assessment"):
                if st.session_state.workflow.documents:
                    question = "What legal risks and liabilities should we be aware of in the uploaded document?"
                else:
                    question = "What are common legal risks and liabilities I should watch out for?"
                with st.spinner("AI agents are analyzing..."):
                    process_message(question)
                st.rerun()

        with col4:
            if st.button("🎯 Strategy"):
                if st.session_state.workflow.documents:
                    question = "What's the best legal strategy based on the uploaded document?"
                else:
                    question = "What are key principles for developing effective legal strategies?"
                with st.spinner("AI agents are analyzing..."):
                    process_message(question)
                st.rerun()

        # Clear chat button
        if st.button("🗑️ Clear Chat", type="secondary"):
            st.session_state.chat_history = []
            st.rerun()

    # Display agent status (only once, like the reference code)
    if st.session_state.workflow is not None and not st.session_state.status_shown:
        doc_count = len(st.session_state.workflow.documents) if st.session_state.workflow.documents else 0
        st.success("✅ Legal AI agents are ready!")
        if doc_count > 0:
            st.info(f"📊 Using {doc_count} document chunks from uploaded PDFs")
        else:
            st.info("🎯 Ready for general legal assistance (no documents loaded)")
        st.session_state.status_shown = True
    elif st.session_state.workflow is None:
        st.warning("⚠️ Upload PDF documents to get started with document-specific legal analysis.")
        st.session_state.status_shown = False

if __name__ == "__main__":
    main()