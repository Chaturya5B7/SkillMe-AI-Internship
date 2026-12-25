import os
import json
import hashlib
import numpy as np

from pathlib import Path
from dotenv import load_dotenv
from google import genai


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found in Week-3/.env"
    )

client = genai.Client(api_key=API_KEY)

EMBEDDING_MODEL = "gemini-embedding-001"

CACHE_FILE = BASE_DIR / "cache" / "embeddings.json"


# ==========================================
# POLICY FILES
# ==========================================

POLICY_FILES = [
    "refund_policy.txt",
    "shipping_policy.txt",
    "cancellation_policy.txt",
    "return_policy.txt",
    "escalation_policy.txt"
]


# ==========================================
# LOAD POLICY DOCUMENTS
# ==========================================

def load_policies():

    policies = {}

    for filename in POLICY_FILES:

        file_path = BASE_DIR / filename

        if file_path.exists():

            text = file_path.read_text(
                encoding="utf-8"
            )

            policies[filename] = text

        else:
            print(f"Warning: {filename} not found!")

    return policies


# ==========================================
# CHUNK TEXT
# ==========================================

def chunk_text(text, chunk_size=300):

    words = text.split()

    chunks = []

    for i in range(0, len(words), chunk_size):

        chunk = " ".join(
            words[i:i + chunk_size]
        )

        chunks.append(chunk)

    return chunks


# ==========================================
# GENERATE HASH
# ==========================================

def get_hash(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# ==========================================
# LOAD CACHE
# ==========================================

def load_cache():

    if CACHE_FILE.exists():

        with open(
            CACHE_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)

    return {}


# ==========================================
# SAVE CACHE
# ==========================================

def save_cache(cache):

    CACHE_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        CACHE_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(cache, f, indent=2)


# ==========================================
# GENERATE GEMINI EMBEDDINGS
# ==========================================

def get_embedding(text, task_type="RETRIEVAL_DOCUMENT"):

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config={
            "task_type": task_type
        }
    )

    return response.embeddings[0].values


# ==========================================
# LOAD POLICY CHUNKS WITH CACHE
# ==========================================

def load_policy_chunks():

    policies = load_policies()

    cache = load_cache()

    documents = []

    new_embeddings = 0

    for filename, content in policies.items():

        chunks = chunk_text(content)

        for index, chunk in enumerate(chunks):

            chunk_hash = get_hash(
                EMBEDDING_MODEL
                + ":RETRIEVAL_DOCUMENT:"
                + chunk
            )

            if chunk_hash not in cache:

                embedding = get_embedding(
                    chunk,
                    task_type="RETRIEVAL_DOCUMENT"
                )

                cache[chunk_hash] = embedding

                new_embeddings += 1

            documents.append({
                "file": filename,
                "chunk_id": index,
                "text": chunk,
                "embedding": cache[chunk_hash]
            })

    if new_embeddings > 0:
        save_cache(cache)

    print(
        f"New embeddings generated: {new_embeddings}"
    )

    return documents


# ==========================================
# COSINE SIMILARITY
# ==========================================

def cosine_similarity(vector1, vector2):

    a = np.array(vector1, dtype=float)

    b = np.array(vector2, dtype=float)

    denominator = (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    similarity = np.dot(a, b) / denominator

    return float(similarity)


# ==========================================
# SEARCH POLICY DOCUMENTS
# ==========================================

def search_policy_docs(query: str, top_k=3):

    documents = load_policy_chunks()

    if not documents:
        return []

    query_embedding = get_embedding(
        query,
        task_type="RETRIEVAL_QUERY"
    )

    results = []

    for document in documents:

        similarity = cosine_similarity(
            query_embedding,
            document["embedding"]
        )

        results.append({
            "file": document["file"],
            "chunk_id": document["chunk_id"],
            "text": document["text"],
            "score": round(similarity, 4)
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    top_k = max(
        1,
        min(int(top_k), len(results))
    )

    return results[:top_k]


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("\n================================")
    print("TICKETPILOT WEEK 3 - GEMINI RAG")
    print("================================")

    documents = load_policy_chunks()

    print(
        f"\nTotal policy chunks: {len(documents)}"
    )

    print("\nEmbedding cache ready!")

    print("\n================================")
    print("TESTING POLICY RETRIEVAL")
    print("================================")

    query = "Can I get a refund after 10 days?"

    print(
        f"\nCustomer Question: {query}"
    )

    results = search_policy_docs(
        query=query,
        top_k=3
    )

    for index, result in enumerate(
        results,
        start=1
    ):

        print(f"\nResult {index}")

        print(
            "Policy File:",
            result["file"]
        )

        print(
            "Chunk ID:",
            result["chunk_id"]
        )

        print(
            "Similarity Score:",
            result["score"]
        )

        print(
            "Policy Text:",
            result["text"]
        )

    print("\n================================")
    print("RAG TEST COMPLETED")
    print("================================")