import os
from typing import Optional, List
from dotenv import load_dotenv

from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain.tools.retriever import create_retriever_tool
from langchain_core.documents import Document
from langchain_tavily import TavilySearch

from utils import create_llm, get_embeddings

load_dotenv()


class LegalAgentsWorkflow:
    def __init__(self, 
                 documents: Optional[List[Document]] = None,
                 llm = None,
                 embeddings = None,
                 pdf_folder: str = "pdfs/",
                 use_memory: bool = True):

        self.pdf_folder = pdf_folder
        self.use_memory = use_memory
        
        # Initialize components
        self.documents = documents if documents is not None else self._load_default_documents()
        self.llm = llm if llm is not None else create_llm()
        self.embeddings = embeddings if embeddings is not None else get_embeddings()
        
        # Create knowledge base
        if self.documents:
            self.db = Chroma.from_documents(
                documents=self.documents,
                embedding=self.embeddings,
                collection_name="legal_workflow_docs"
            )
            self.retriever = self.db.as_retriever(search_type="similarity", search_kwargs={"k": 5})
            self.retriever_tool = create_retriever_tool(
                self.retriever,
                "document_retriever",
                "Search and retrieve relevant information from legal documents in the knowledge base",
            )
        else:
            self.db = None
            self.retriever = None
            self.retriever_tool = None
        
        self.search_tool = TavilySearch(max_results=3)
        
        self.memory = MemorySaver() if self.use_memory else None
        self._init_agents()
        self.workflow = self._build_supervisor()
    
    def _load_default_documents(self) -> List[Document]:
        """Load and chunk PDFs from the default pdfs folder."""
        if not os.path.exists(self.pdf_folder):
            return []
            
        docs = []
        for file in os.listdir(self.pdf_folder):
            if file.endswith(".pdf"):
                loader = PyPDFLoader(os.path.join(self.pdf_folder, file))
                docs.extend(loader.load())
        
        if not docs:
            return []
            
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        return splitter.split_documents(docs)
    
    def _init_agents(self):
        """Initialize specialized legal agents using create_react_agent."""
        
        researcher_tools = [self.search_tool]
        if self.retriever_tool:
            researcher_tools.append(self.retriever_tool)
        
        researcher_prompt = (
            "You are a Legal Researcher specialist with expertise in finding and analyzing legal cases and precedents.\n\n"
            "INSTRUCTIONS:\n"
            "- ALWAYS start by searching the knowledge base using the document_retriever tool first\n"
            "- Find and cite relevant legal cases and precedents using available tools\n"
            "- Provide detailed research summaries with proper citations\n"
            "- Reference specific sections from uploaded documents when available\n"
            "- Search both knowledge base and external sources for comprehensive research\n"
            "- Even if query doesn't mention documents, check knowledge base for relevant materials\n"
            "- After reviewing knowledge base, use web search for additional cases and precedents\n"
            "- Respond ONLY with the results of your research, do NOT include ANY other text."
        )

        self.legal_researcher = create_react_agent(
            self.llm,
            researcher_tools,
            prompt=researcher_prompt,
            name="Legal Researcher"
        )
        
        analyst_tools = []
        if self.retriever_tool:
            analyst_tools.append(self.retriever_tool)
        
        analyst_prompt = (
            "You are a Contract Analyst specialist with expertise in reviewing and analyzing contracts.\n\n"
            "INSTRUCTIONS:\n"
            "- ALWAYS start by searching the knowledge base using the document_retriever tool first\n"
            "- Review contracts thoroughly and systematically\n"
            "- Identify key terms, obligations, and potential issues\n"
            "- Reference specific clauses from documents when available\n"
            "- Analyze contract structure and completeness\n"
            "- Identify potential risks and opportunities in contract terms\n"
            "- Provide detailed analysis of contractual obligations\n"
            "- Even for general contract questions, check knowledge base for specific documents\n"
            "- Respond ONLY with the results of your analysis, do NOT include ANY other text."
        )

        self.contract_analyst = create_react_agent(
            self.llm,
            analyst_tools,
            prompt=analyst_prompt,
            name="Contract Analyst"
        )
        
        strategist_tools = [self.search_tool]
        if self.retriever_tool:
            strategist_tools.append(self.retriever_tool)
        
        strategist_prompt = (
            "You are a Legal Strategist specialist with expertise in developing comprehensive legal strategies.\n\n"
            "INSTRUCTIONS:\n"
            "- ALWAYS start by searching the knowledge base using the document_retriever tool first\n"
            "- Develop comprehensive legal strategies based on analysis\n"
            "- Provide actionable recommendations and next steps\n"
            "- Consider both risks and opportunities in legal matters\n"
            "- Synthesize information from research and contract analysis\n"
            "- Provide strategic guidance for legal decision-making\n"
            "- Balance legal compliance with business objectives\n"
            "- Base recommendations on specific documents provided, referencing relevant sections\n"
            "- After reviewing uploaded materials, use web search for additional context if needed\n"
            "- Respond ONLY with the results of your strategic analysis, do NOT include ANY other text."
        )

        self.legal_strategist = create_react_agent(
            self.llm,
            strategist_tools,
            prompt=strategist_prompt,
            name="Legal Strategist"
        )
    
    def _build_supervisor(self):
        """Build the supervisor workflow using create_supervisor."""
        
        supervisor_prompt = (
            "You are a Legal Team Lead coordinating a team of specialized legal agents.\n\n"
            "TEAM MEMBERS:\n"
            "1. **legal_researcher** - Expert in legal precedents, case law, and statutory research\n"
            "2. **contract_analyst** - Expert in contract review, terms analysis, and risk assessment\n"
            "3. **legal_strategist** - Expert in legal strategy, planning, and recommendations\n\n"
            "INSTRUCTIONS:\n"
            "- Analyze user queries and automatically determine what type of legal work is needed\n"
            "- Assign work to one agent at a time, do NOT call agents in parallel\n"
            "- Do NOT do any work yourself - always delegate to the appropriate specialist\n"
            "- All agents will check uploaded documents first using their document_retriever tool\n"
            "- For comprehensive analysis, use multiple agents sequentially\n"
            "- Ensure each agent completes their task before moving to the next\n\n"
            "ROUTING RULES:\n"
            "- Contract terms, clauses, obligations, agreements → **contract_analyst**\n"
            "- Legal precedents, case law, statutes, research → **legal_researcher**\n"
            "- Risk analysis, liability assessment, compliance → **legal_strategist**\n"
            "- Strategic planning, recommendations, next steps → **legal_strategist**\n"
            "- Document review, analysis, interpretation → **contract_analyst**\n"
            "- Legal research, finding cases, statutory analysis → **legal_researcher**\n\n"
            "EXAMPLES:\n"
            "- 'What are the key terms?' → contract_analyst\n"
            "- 'Find cases on breach' → legal_researcher\n"
            "- 'What legal risks?' → legal_strategist\n"
            "- 'Is this compliant?' → legal_researcher then contract_analyst\n"
            "- 'What's the strategy?' → legal_strategist"
        )
        
        supervisor = create_supervisor(
            model=self.llm,
            agents=[
                self.legal_researcher,
                self.contract_analyst,
                self.legal_strategist
            ],
            prompt=supervisor_prompt,
            add_handoff_back_messages=True,
            output_mode="full_history"
        )
        
        if self.use_memory:
            return supervisor.compile(checkpointer=self.memory)
        else:
            return supervisor.compile()
    
    def analyze_document(self, query: str, analysis_type: str = "Custom Query", thread_id: str = "default"):
        """Analyze documents using intelligent agent routing based on query content."""

        # Prepare state with just the original query - agents will determine what to do
        initial_state = {
            "messages": [HumanMessage(content=query)]
        }

        # Configure for memory if enabled
        if self.use_memory:
            config = {"configurable": {"thread_id": thread_id}}
            result = self.workflow.invoke(initial_state, config=config)
        else:
            result = self.workflow.invoke(initial_state)
        return result
    
    def stream_analysis(self, query: str, thread_id: str = "default"):
        """Stream the analysis process using intelligent agent routing."""

        initial_state = {
            "messages": [HumanMessage(content=query)]
        }

        if self.use_memory:
            config = {"configurable": {"thread_id": thread_id}}
            return self.workflow.stream(initial_state, config=config)
        else:
            return self.workflow.stream(initial_state)
    
    def add_documents(self, documents: List[Document]):
        """Add documents to the knowledge base."""
        if not self.db:
            self.db = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                collection_name="legal_workflow_docs"
            )
            self.retriever = self.db.as_retriever(search_type="similarity", search_kwargs={"k": 5})
            self.retriever_tool = create_retriever_tool(
                self.retriever,
                "document_retriever",
                "Search and retrieve relevant information from legal documents in the knowledge base",
            )
            # Re-initialize agents with new retriever tool
            self._init_agents()
            self.workflow = self._build_supervisor()
        else:
            # Add to existing database
            self.db.add_documents(documents)
    
    def clear_documents(self):
        """Clear all documents from the knowledge base."""
        if self.db:
            self.db.delete_collection()
            self.db = None
            self.retriever = None
            self.retriever_tool = None
            # Re-initialize agents without retriever tool
            self._init_agents()
            self.workflow = self._build_supervisor()

if __name__ == "__main__":
    # Example usage
    workflow = LegalAgentsWorkflow()

    test_queries = [
        ("What are the key terms in this contract?", "Contract Review"),
        ("What was the first was the first question?", "Legal Research"),
        ("What legal risks should we be aware of?", "Risk Assessment"),
        ("Is this document compliant with regulations?", "Compliance Check"),
        ("What's the best legal strategy for this situation?", "Custom Query")
    ]
    
    for query, analysis_type in test_queries[:2]:
        print(f"\n{'='*60}")
        print(f"Analysis Type: {analysis_type}")
        print(f"Query: {query}")
        print('='*60)
        
        result = workflow.analyze_document(query)
      
        # Print the final response
        if "messages" in result:
            for message in result["messages"]:
                print(message)
                if hasattr(message, 'content') and message.content:
                    print(f"\nResponse: {message.content}")