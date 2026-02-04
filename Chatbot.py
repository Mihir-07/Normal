"""
HR Chatbot API - Single File Demo
Run with: python hr_chatbot_api.py
Docs at: http://localhost:8000/docs
"""

import os
from typing import List
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage


# ============================================================
# CONFIGURATION - EDIT THESE VALUES
# ============================================================
GOOGLE_API_KEY = "AIzaSyBEpQjWZz1pzuUTxwg0NoCZKHaaf-61jLI"  # Your Google API key
PDF_PATH = r"C:\Users\mihir\Downloads\Leave.pdf"  # Single PDF or folder path
# ============================================================


# Set API key
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

# FastAPI app
app = FastAPI(
    title="HR Chatbot API",
    description="RAG-based HR Assistant - Demo Version",
    version="1.0.0"
)

# Global variables
vectorstore = None
retriever = None
llm = None
chat_history: List = []
documents_count = 0
chunks_count = 0


# Request/Response Models
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    answer: str
    sources_count: int

class ClearResponse(BaseModel):
    message: str
    status: str


def initialize_chatbot():
    """Initialize the RAG chatbot."""
    global vectorstore, retriever, llm, documents_count, chunks_count
    
    print("📚 Loading documents...")
    
    # Load PDFs
    path = Path(PDF_PATH)
    if path.is_dir():
        loader = DirectoryLoader(str(path), glob="**/*.pdf", loader_cls=PyPDFLoader)
    else:
        loader = PyPDFLoader(str(path))
    
    documents = loader.load()
    documents_count = len(documents)
    print(f"✅ Loaded {documents_count} page(s)")
    
    # Split into chunks
    print("✂️ Splitting into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    chunks_count = len(chunks)
    print(f"✅ Created {chunks_count} chunks")
    
    # Create vector store
    print("🧠 Creating vector store...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    print("✅ Vector store ready!")
    
    # Initialize LLM
    print("🚀 Initializing Gemini...")
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
        max_output_tokens=2048
    )
    
    print("✅ HR Chatbot initialized!")


# Prompt template
SYSTEM_PROMPT = """You are an HR Assistant.
Your role is to help employees understand company policies, procedures, and benefits.

Guidelines:
- Be helpful, empathetic, and professional
- Base answers ONLY on the provided policy documents
- If info is not in documents, say "I don't have that information in the policy documents. Please contact HR directly."
- Keep answers clear and concise

Context from policy documents:
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])


@app.on_event("startup")
async def startup():
    """Initialize on startup."""
    try:
        initialize_chatbot()
    except Exception as e:
        print(f"❌ Failed to initialize: {e}")


@app.get("/")
async def root():
    """API info."""
    return {
        "name": "HR Chatbot API",
        "endpoints": {
            "/chat": "POST - Send a message",
            "/clear": "POST - Clear chat history",
            "/docs": "GET - Swagger UI"
        }
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat with the HR bot."""
    global chat_history
    
    if retriever is None or llm is None:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    
    # Retrieve relevant docs
    docs = retriever.invoke(request.message)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # Create messages
    messages = prompt.format_messages(
        context=context,
        chat_history=chat_history,
        question=request.message
    )
    
    # Get response
    response = llm.invoke(messages)
    answer = response.content
    
    # Update history (keep last 20 messages)
    chat_history.append(HumanMessage(content=request.message))
    chat_history.append(AIMessage(content=answer))
    if len(chat_history) > 20:
        chat_history = chat_history[-20:]
    
    return ChatResponse(answer=answer, sources_count=len(docs))


@app.post("/clear", response_model=ClearResponse)
async def clear_chat():
    """Clear chat history."""
    global chat_history
    chat_history = []
    return ClearResponse(message="Chat history cleared!", status="success")


@app.get("/status")
async def status():
    """Get chatbot status."""
    return {
        "status": "ready" if retriever else "not initialized",
        "documents_loaded": documents_count,
        "chunks_created": chunks_count,
        "pdf_path": PDF_PATH
    }


# ============================================================
# RUN THE SERVER
# ============================================================
if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════╗
║           HR Chatbot API - Demo                  ║
╠══════════════════════════════════════════════════╣
║  📍 API:  http://localhost:8000                  ║
║  📚 Docs: http://localhost:8000/docs             ║
╚══════════════════════════════════════════════════╝
    """)
    uvicorn.run(app, host="0.0.0.0", port=8000)