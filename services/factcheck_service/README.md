# FactCheck Service (RAG Pipeline)

This service utilizes Retrieval-Augmented Generation (RAG) to cross-reference identified factual claims against a trusted knowledge base. It is explicitly invoked *only* on segments flagged as `checkworthy=true` by the upstream ClaimCheck service, significantly optimizing latency.

## Architecture
1. **Vector Embeddings**: Uses `sentence-transformers/all-MiniLM-L6-v2` to map claims into dense semantic vectors. This model was explicitly selected for its phenomenal speed-to-accuracy ratio.
2. **Vector Store**: Uses `FAISS` (Facebook AI Similarity Search) with `IndexFlatL2` for ultra-fast nearest-neighbor lookups against our curated evidence array.
3. **Fallback Logic**: If the FAISS distance score indicates a low-confidence match (meaning we lack local evidence for the claim), the service gracefully falls back to a live **Wikipedia API query** to prevent hallucination silos and verify niche claims.

## Technical Context: Missing NLI
In a heavy, enterprise-grade fact-checker, evaluating the absolute verdict ("true" vs "false") requires a secondary Natural Language Inference (NLI) cross-encoder (like RoBERTa-large-MNLI) to determine if the retrieved FAISS evidence *entails* or *contradicts* the claim. 

This prototype deliberately simulates the verdict scoring via semantic distance heuristics, leaving the final linguistic, logical contradiction handling to the GenAI Service downstream. This prevents us from having to run a 3rd heavy transformer model in the pipeline.
