# LegalEase AI

![LegalEase AI Interface](resources/screen.png)

## Intelligent Legal Document Analysis with AI Agents

LegalEase AI is a powerful Streamlit application that leverages multiple specialized AI agents to provide comprehensive legal document analysis, contract review, legal research, and strategic planning assistance.

## Workflow

![LegalEase AI Workflow](resources/workflow.png)

## Features

### Multi-Agent AI System

- **Legal Researcher** - Finds cases, precedents, and conducts legal research
- **Contract Analyst** - Reviews contracts and identifies key terms, obligations, and issues
- **Legal Strategist** - Develops strategies and actionable recommendations

### Core Capabilities

- **Document Analysis** - Upload and analyze PDF legal documents
- **Contract Review** - Comprehensive contract analysis and risk assessment
- **Legal Research** - Find relevant cases, precedents, and statutory information
- **Risk Assessment** - Identify legal risks and compliance issues
- **Strategic Planning** - Get actionable legal strategies and recommendations
- **Interactive Chat** - Natural language interface with AI legal experts

### Key Technologies

- **LangGraph** - Orchestrates multi-agent workflows with intelligent routing
- **LangChain** - Powers document processing and AI interactions
- **Streamlit** - Provides intuitive web interface
- **ChromaDB** - Vector database for document retrieval
- **Multiple LLM Support** - Works with Google Gemini, OpenAI, Groq, and more

## Requirements

- Python 3.13+
- API keys for your chosen LLM provider (Google Gemini, OpenAI, etc.)
- Tavily API key for web search functionality

## Installation

1. **Clone the repository:**

   ```bash
   git clone <repository-url>
   cd legal-ease-ai
   ```

2. **Install dependencies using uv:**

   ```bash
   uv sync
   ```

3. **Set up environment variables:**

   Create a `.env` file in the root directory:

   ```env
   # LLM Configuration
   LLM_PROVIDER=google_genai
   LLM_MODEL=gemini-2.5-flash
   LLM_TEMPERATURE=0.1

   # API Keys
   GOOGLE_API_KEY=your_google_api_key_here
   OPENAI_API_KEY=your_openai_key_here
   GROQ_API_KEY=your_groq_key_here
   TAVILY_API_KEY=your_tavily_key_here
   ```

## Usage

### Running the Application

```bash
streamlit run streamlit_app.py
```

The application will open in your browser at `http://localhost:8501`

### Using the Interface

1. **Upload Documents**: Use the sidebar to upload PDF legal documents
2. **Chat Interface**: Ask questions about your documents or general legal topics
3. **Quick Actions**: Use preset buttons for common tasks:
   - Contract Review
   - Legal Research
   - Risk Assessment
   - Strategy Development

### Example Queries

- "What are the key terms in this contract?"
- "Find relevant legal precedents for breach of contract"
- "What legal risks should we be aware of in this agreement?"
- "What's the best legal strategy for this situation?"

## Architecture

### Multi-Agent Workflow

The system uses a supervisor pattern to coordinate three specialized agents:

```python
# Example usage
workflow = LegalAgentsWorkflow(documents=uploaded_docs)
result = workflow.analyze_document("What are the contract obligations?")
```

### Document Processing Pipeline

1. **PDF Upload** - Documents uploaded through Streamlit interface
2. **Text Extraction** - PyPDFLoader extracts text content
3. **Chunking** - RecursiveCharacterTextSplitter creates manageable chunks
4. **Embedding** - HuggingFace embeddings for semantic search
5. **Vector Storage** - ChromaDB stores embeddings for retrieval
6. **Agent Analysis** - Specialized agents analyze and respond

### Intelligent Agent Routing

The supervisor automatically routes queries to appropriate agents:

- **Contract terms/clauses** → Contract Analyst
- **Legal precedents/research** → Legal Researcher
- **Risk/compliance assessment** → Legal Strategist
- **Strategic planning** → Legal Strategist

## Project Structure

```text
legal-ease-ai/
├── streamlit_app.py          # Main Streamlit application
├── legal_agents_workflow.py  # Multi-agent workflow implementation
├── utils.py                  # Utility functions (LLM, embeddings)
├── pyproject.toml           # Project dependencies
├── .env.example             # Environment variables template
├── resources/               # Images and documentation assets
├── pdfs/                    # Default folder for PDF documents
└── README.md               # This file
```

## Configuration

### LLM Providers

The system supports multiple LLM providers. Configure in `.env`:

```env
# Google Gemini (default)
LLM_PROVIDER=google_genai
LLM_MODEL=gemini-2.5-flash

# OpenAI
LLM_PROVIDER=openai
LLM_MODEL=gpt-4

# Groq
LLM_PROVIDER=groq
LLM_MODEL=llama-3.1-70b-versatile
```

```python
workflow = LegalAgentsWorkflow(
    documents=documents,
    use_memory=True  # Enables conversation memory
)
```

## Disclaimer

This tool is designed to assist with legal analysis but should not replace professional legal advice. Always consult with qualified legal professionals for important legal matters.
