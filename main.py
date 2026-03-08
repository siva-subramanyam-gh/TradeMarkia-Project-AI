from fastapi import FastAPI
from pydantic import BaseModel
import faiss
import joblib
from sentence_transformers import SentenceTransformer
from cache import SemanticCache

app = FastAPI(title="Semantic Search & Cache API")

# Global state variables
embed_model = None
db = None
docs = None
pca = None
gmm = None
semantic_cache = None

class QueryRequest(BaseModel):
    query: str

@app.on_event("startup")
async def load_models():
    global embed_model, db, docs, pca, gmm, semantic_cache
    
    # --- JUSTIFICATION: STATE MANAGEMENT ---
    # Models and indices are loaded into memory exactly once at startup.
    # This ensures maximum throughput for incoming requests, as we avoid the 
    # massive overhead of reading models from disk or initializing them on the fly.
    embed_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    db = faiss.read_index('artifacts/faiss.index')
    docs = joblib.load('artifacts/docs.pkl')
    pca = joblib.load('artifacts/pca.pkl')
    gmm = joblib.load('artifacts/gmm.pkl')
    
    # Initialize our custom cache
    semantic_cache = SemanticCache(threshold=0.85)

@app.post("/query")
async def handle_query(req: QueryRequest):
    txt = req.query
    
    # 1. Embed query
    q_emb = embed_model.encode([txt], convert_to_numpy=True)
    flat_emb = q_emb[0]
    
    # 2. Determine Fuzzy Cluster distribution
    q_pca = pca.transform(q_emb)
    cluster_probs = gmm.predict_proba(q_pca)[0]
    dom_cluster = int(cluster_probs.argmax())
    
    # 3. Check Cache (using the dominant cluster as the key)
    match, score = semantic_cache.check(flat_emb, dom_cluster)
    
    if match:
        return {
            "query": txt,
            "cache_hit": True,
            "matched_query": match["query"],
            "similarity_score": round(score, 3),
            "result": match["result"],
            "dominant_cluster": dom_cluster
        }
        
    # 4. Cache Miss - Compute Result via FAISS
    # We search the FAISS index for the 1 most similar document
    distances, indices = db.search(q_emb, 1)
    best_doc_idx = indices[0][0]
    result_txt = docs[best_doc_idx]
    
    # 5. Store in Cache
    semantic_cache.add(flat_emb, txt, result_txt, dom_cluster)
    
    return {
        "query": txt,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": result_txt[:500] + "...", # Truncated for clean JSON output
        "dominant_cluster": dom_cluster
    }

@app.get("/cache/stats")
async def get_stats():
    total = semantic_cache.stats["hit_count"] + semantic_cache.stats["miss_count"]
    hit_rate = semantic_cache.stats["hit_count"] / total if total > 0 else 0.0
    
    return {
        "total_entries": semantic_cache.stats["total_entries"],
        "hit_count": semantic_cache.stats["hit_count"],
        "miss_count": semantic_cache.stats["miss_count"],
        "hit_rate": round(hit_rate, 3)
    }

@app.delete("/cache")
async def flush_cache():
    semantic_cache.flush()
    return {"message": "Cache flushed successfully"}