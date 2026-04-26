from fastapi import FastAPI
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer

app = FastAPI()

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="pdf_chunks")


class QueryRequest(BaseModel):
    query: str
    top_k: int = 3


@app.get("/")
def home():
    return {"message": "Nestack PDF Vector API Running"}


@app.post("/query")
def query_pdf(data: QueryRequest):
    query_embedding = model.encode(data.query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=data.top_k
    )

    output = []

    for i in range(len(results["documents"][0])):
        output.append({
            "chunk_text": results["documents"][0][i],
            "page_number": results["metadatas"][0][i]["page_number"],
            "score": results["distances"][0][i]
        })

    return output