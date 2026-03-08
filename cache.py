import numpy as np

class SemanticCache:
    def __init__(self, threshold=0.85):
        # --- JUSTIFICATION: TUNABLE THRESHOLD ---
        # The threshold of 0.85 is carefully chosen for cosine similarity on MiniLM embeddings.
        # > 0.90 is often too strict, missing differently phrased questions.
        # < 0.80 causes false positives, returning unrelated cached answers.
        # 0.85 acts as a sweet spot where semantic meaning is preserved despite lexical changes.
        self.threshold = threshold
        
        # --- JUSTIFICATION: DATA STRUCTURE ---
        # Instead of a flat list, the cache is a dictionary keyed by cluster ID.
        # When a query comes in, we only compare it against cached queries in its dominant cluster.
        # This reduces lookup time complexity from O(N) to roughly O(N/k), 
        # making the cache highly scalable as traffic grows.
        self.store = {} 
        self.stats = {
            "total_entries": 0,
            "hit_count": 0,
            "miss_count": 0
        }
        
    def _cosine_sim(self, vec_a, vec_b):
        dot = np.dot(vec_a, vec_b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def check(self, q_emb, cluster_id):
        if cluster_id not in self.store:
            return None, 0.0
            
        best_match = None
        best_score = -1.0
        
        # Only search within the specific semantic cluster
        for entry in self.store[cluster_id]:
            score = self._cosine_sim(q_emb, entry['emb'])
            if score > best_score:
                best_score = score
                best_match = entry
                
        if best_score >= self.threshold:
            self.stats["hit_count"] += 1
            return best_match, float(best_score)
            
        self.stats["miss_count"] += 1
        return None, 0.0

    def add(self, q_emb, query_text, result_text, cluster_id):
        if cluster_id not in self.store:
            self.store[cluster_id] = []
            
        self.store[cluster_id].append({
            "emb": q_emb,
            "query": query_text,
            "result": result_text
        })
        self.stats["total_entries"] += 1

    def flush(self):
        self.store = {}
        self.stats = {
            "total_entries": 0,
            "hit_count": 0,
            "miss_count": 0
        }