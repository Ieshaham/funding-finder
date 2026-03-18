# main.py — the API users talk to
from dotenv import load_dotenv
import os
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import chromadb

load_dotenv()

app        = FastAPI()
embedder   = SentenceTransformer("all-MiniLM-L6-v2")
oai        = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
chroma     = chromadb.PersistentClient(path="./chroma_db")
collection = chroma.get_collection("my_docs")

class Question(BaseModel):
    question: str

@app.post("/ask")
async def ask(body: Question):

    q_vector = embedder.encode(body.question).tolist()

    results  = collection.query(
        query_embeddings=[q_vector],
        n_results=3
    )
    chunks   = results["documents"][0]

    context  = "\n\n".join(chunks)
    prompt   = f"""You are a grant finder assistant helping small business owners 
    find relevant funding. Only recommend grants from the context below. 
    Always include grant name, amount and deadline if available.

Context:
{context}

Question: {body.question}"""

    response = oai.chat.completions.create(
        model    = "gpt-4o-mini",
        messages = [
            {"role": "system", "content": "You are a helpful grant finder assistant."},
            {"role": "user",   "content": prompt}
        ]
    )

    return {"answer": response.choices[0].message.content}