import json
import os
import shutil

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ---------------------------
# Load Environment Variables
# ---------------------------
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env")

# ---------------------------
# Remove old ChromaDB
# ---------------------------
if os.path.exists("chroma_db"):
    shutil.rmtree("chroma_db")

# ---------------------------
# Load Catalog
# ---------------------------
with open("data/catalog.json", "r", encoding="utf-8") as f:
    catalog = json.load(f)

print(f"Loaded {len(catalog)} assessments.")

# ---------------------------
# Convert to LangChain Documents
# ---------------------------
documents = []

for item in catalog:

    page_content = f"""
Assessment Name:
{item.get('name', '')}

Description:
{item.get('description', '')}

Job Levels:
{", ".join(item.get("job_levels", []))}

Languages:
{", ".join(item.get("languages", []))}

Duration:
{item.get("duration", "")}

Remote Testing:
{item.get("remote", "")}

Adaptive:
{item.get("adaptive", "")}
"""

    metadata = {
        "entity_id": str(item.get("entity_id", "")),
        "name": item.get("name", ""),
        "url": item.get("link", "")
    }

    documents.append(
        Document(
            page_content=page_content.strip(),
            metadata=metadata,
        )
    )

print(f"Created {len(documents)} LangChain documents.")

# ---------------------------
# Hugging Face Embeddings
# ---------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ---------------------------
# Create Chroma Vector Store
# ---------------------------
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="chroma_db",
    collection_name="shl_catalog",
)

print("✅ ChromaDB created successfully!")
print("📁 Stored in ./chroma_db")