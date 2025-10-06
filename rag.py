import os
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.schema import HumanMessage, SystemMessage
from PyPDF2 import PdfReader
from dotenv import load_dotenv

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()
app = FastAPI(title="PDF RAG Health Assistant")

# -----------------------------
# Chroma DB setup
# -----------------------------
CHROMA_DIR = "chroma_db"
os.makedirs(CHROMA_DIR, exist_ok=True)

embeddings = AzureOpenAIEmbeddings(
    deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION")
)

vectordb = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embeddings
)

# -----------------------------
# Azure Chat Client
# -----------------------------
chat_client = AzureChatOpenAI(
    deployment_name=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION")
)

# -----------------------------
# Helper: Extract text chunks
# -----------------------------
def extract_chunks_from_pdf(file_path, chunk_size=200):
    try:
        reader = PdfReader(file_path)
    except Exception:
        return []

    chunks = []
    for page in reader.pages:
        text = page.extract_text() or ""
        words = text.split()
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i+chunk_size])
            if len(chunk.split()) > 2:
                chunks.append(chunk)
    return chunks

# -----------------------------
# Upload endpoint
# -----------------------------
@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        os.makedirs("pdf_data", exist_ok=True)
        save_path = f"pdf_data/{file.filename}"
        contents = await file.read()
        with open(save_path, "wb") as f:
            f.write(contents)

        chunks = extract_chunks_from_pdf(save_path)
        if not chunks:
            return {"file": file.filename, "chunks_stored": 0, "warning": "No extractable text found."}

        # Add chunks to Chroma
        vectordb.add_texts(chunks, metadatas=[{"source": file.filename}] * len(chunks))

        return {"file": file.filename, "chunks_stored": len(chunks)}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# -----------------------------
# Ask endpoint
# -----------------------------
@app.post("/ask")
async def ask_question(question: dict):
    try:
        # Retrieve similar chunks from vector DB
        docs = vectordb.similarity_search(question["question"], k=3)
        context = "\n".join([doc.page_content for doc in docs])

        messages = [
            SystemMessage(content="You are a helpful medical assistant."),
            HumanMessage(content=f"Context:\n{context}\n\nQuestion:\n{question['question']}")
        ]

        response = await chat_client.agenerate(messages=[messages])
        return {"response": response.generations[0][0].text}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# -----------------------------
# Optional: Conversation history
# -----------------------------
conversation_history = []

@app.get("/conversation")
def get_history():
    return conversation_history
