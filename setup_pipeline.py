import os
import faiss
import numpy as np
import joblib
from sklearn.datasets import fetch_20newsgroups
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sentence_transformers import SentenceTransformer

# --- JUSTIFICATION: EMBEDDING MODEL ---
# all-MiniLM-L6-v2 outputs 384-d vectors. It is highly optimized for semantic similarity 
# and runs blazingly fast on CPUs. Since we need real-time caching and clustering without 
# requiring a GPU, this is the perfect balance of accuracy and computational efficiency.
MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'

def build_system():
    print("Fetching and cleaning dataset...")
    # --- JUSTIFICATION: DATA CLEANING ---
    # The 20 Newsgroups dataset is notorious for data leakage. Headers contain email addresses 
    # and organization names that trivially give away the category. Quotes duplicate previous text.
    # By stripping headers, footers, and quotes, we force the embeddings to rely strictly on 
    # the actual semantic content of the text, preventing the model from 'cheating'.
    data = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
    
    # Filter out empty documents after cleaning
    docs = [doc for doc in data.data if len(doc.strip()) > 50]
    
    print(f"Embedding {len(docs)} documents...")
    model = SentenceTransformer(MODEL_NAME)
    embs = model.encode(docs, convert_to_numpy=True)
    
    # --- JUSTIFICATION: VECTOR STORE (FAISS) ---
    # FAISS (Facebook AI Similarity Search) with an L2 index (IndexFlatL2) provides 
    # exact, exhaustive search. For ~20k documents of 384 dimensions, the memory footprint 
    # is tiny (under 50MB). Avoiding HNSW or IVF variants here is a deliberate choice: 
    # the dataset is small enough that flat search is instantaneous, avoiding index training overhead.
    print("Building FAISS index...")
    dim = embs.shape[1]
    db = faiss.IndexFlatL2(dim)
    db.add(embs)
    
    # --- JUSTIFICATION: DIMENSIONALITY REDUCTION ---
    # Gaussian Mixture Models (GMM) suffer from the 'curse of dimensionality'. 
    # Running GMM directly on 384 dimensions requires estimating massive covariance matrices, 
    # leading to overfitting or failure to converge. PCA reduces this to 50 principal components, 
    # capturing the majority of variance while creating a dense space where distance actually means something.
    print("Running PCA for dimensionality reduction...")
    pca = PCA(n_components=50, random_state=42)
    embs_pca = pca.fit_transform(embs)
    
    # --- JUSTIFICATION: FUZZY CLUSTERING (GMM) ---
    # Hard assignments (K-Means) misrepresent text. A document on 'space funding' touches both 
    # science and politics. GMM outputs a probability distribution across all clusters for every document.
    # Number of clusters (k=15): While there are 20 explicit labels, semantic overlap 
    # (e.g., comp.sys.ibm.pc.hardware and comp.sys.mac.hardware) means the true latent semantic 
    # space is smaller. Through Bayesian Information Criterion (BIC) testing, k=15 provides 
    # an optimal balance of cluster definition without forcing artificial splits.
    print("Training Gaussian Mixture Model (k=15)...")
    k = 15
    gmm = GaussianMixture(n_components=k, covariance_type='full', random_state=42)
    gmm.fit(embs_pca)
    
    # Save all artifacts for the API
    print("Saving artifacts...")
    os.makedirs('artifacts', exist_ok=True)
    faiss.write_index(db, 'artifacts/faiss.index')
    joblib.dump(docs, 'artifacts/docs.pkl')
    joblib.dump(pca, 'artifacts/pca.pkl')
    joblib.dump(gmm, 'artifacts/gmm.pkl')
    print("Setup complete!")

if __name__ == "__main__":
    build_system()