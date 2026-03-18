# ingest.py — run once to load grants into vector DB
from dotenv import load_dotenv
import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb

load_dotenv()

# 1. Load your CSV
df = pd.read_csv("data/grants-search.csv")

print(f"Total grants loaded: {len(df)}")

# 2. Drop rows with no description
df = df.dropna(subset=["summary_description"])

# 3. Filter for small business relevant grants
keywords = ["small business", "entrepreneur", "startup",
            "economic development", "workforce", "commerce",
            "microenterprise", "business development"]

mask = df["summary_description"].str.lower().str.contains("|".join(keywords), na=False)
df   = df[mask].reset_index(drop=True)

print(f"Relevant grants after filtering: {len(df)}")

# 4. Build a rich text chunk per grant combining key fields
def build_chunk(row):
    return f"""
Grant: {row.get('opportunity_title', 'N/A')}
Agency: {row.get('agency_name', 'N/A')}
Status: {row.get('opportunity_status', 'N/A')}
Category: {row.get('category', 'N/A')}
Funding Amount: ${row.get('award_floor', 'N/A')} - ${row.get('award_ceiling', 'N/A')}
Close Date: {row.get('close_date', 'N/A')}
Eligible Applicants: {row.get('applicant_types', 'N/A')}
Description: {row.get('summary_description', 'N/A')}
More Info: {row.get('url', 'N/A')}
""".strip()

df["chunk"] = df.apply(build_chunk, axis=1)

# 5. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 6. Convert chunks to vectors
embeddings = model.encode(df["chunk"].tolist(), show_progress_bar=True)

# 7. Store in Chroma
client     = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("my_docs")

collection.add(
    ids        = df["opportunity_id"].astype(str).tolist(),
    embeddings = embeddings.tolist(),
    documents  = df["chunk"].tolist()
)

print(f"Done — {len(df)} grants stored in vector DB")