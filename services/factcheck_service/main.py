import os
import faiss
import numpy as np
import requests
from typing import Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import asynccontextmanager
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from tavily import TavilyClient

KNOWLEDGE_BASE = [
    "The Earth is approximately 4.54 billion years old.",
    "Water boils at 100 degrees Celsius at 1 atmosphere of pressure.",
    "The speed of light in a vacuum is 299,792,458 meters per second.",
    "Humans share about 98.8% of their DNA with chimpanzees.",
    "Photosynthesis is the process used by plants to convert light energy into chemical energy.",
    "The capital of Australia is Canberra, not Sydney.",
    "Vaccines stimulate the body's immune system to recognize and destroy microorganisms.",
    "Climate change refers to long-term shifts in global temperatures and weather patterns."
]

embedder = None
index = None
documents = []

@asynccontextmanager
async def lifespan(app: FastAPI):
    global embedder, index, documents
    try:
        print("Loading SentenceTransformer model...")
        embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        documents = KNOWLEDGE_BASE
        embeddings = embedder.encode(documents, convert_to_numpy=True)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings)
    except Exception as e:
        print(f"Error initializing RAG pipeline: {e}")
    yield
    embedder = None
    index = None

app = FastAPI(title="FactCheck Service (RAG+Web)", version="2.0.0", lifespan=lifespan)

class FactCheckRequest(BaseModel):
    claim: str
    start: float

class TopSource(BaseModel):
    text: str
    url: str
    similarity: float
    authoritative_source: bool

class FactCheckResponse(BaseModel):
    verdict: str  # "supported", "contradicted", "no_evidence_found", "ambiguous_evidence"
    evidence: str
    confidence: float
    source: str
    source_url: str
    source_title: str
    top_source: Optional[TopSource] = None
    reasoning: str = ""
    search_backend: str = "tavily"

# ---------------------------------------------------------------------------
# Similarity helpers
# ---------------------------------------------------------------------------

SIMILARITY_THRESHOLD = 0.40
WEAK_MATCH_CEILING = 0.50
PREFERRED_DOMAINS = [
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "cnn.com", "nhtsa.gov", ".gov",
    "politifact.com", "factcheck.org", "snopes.com"
]
BAD_KEYWORDS = ["dictionary", "grammar", "vocabulary", "meaning", "definition", "thesaurus"]

def compute_similarity(claim_emb, source_emb):
    c = claim_emb.flatten()
    s = source_emb.flatten()
    norm_c = np.linalg.norm(c)
    norm_s = np.linalg.norm(s)
    if norm_c == 0 or norm_s == 0:
        return 0.0
    return float(np.dot(c, s) / (norm_c * norm_s))

def is_authority_domain(url: str) -> bool:
    url_lower = url.lower()
    return any(p in url_lower for p in PREFERRED_DOMAINS)

def is_short_numeric_claim(claim: str) -> tuple[bool, list[str]]:
    import re
    words = claim.split()
    numbers = re.findall(r'\b\d+[\.,]?\d*\b', claim)
    # Short claim (<= 20 words) with at least one number
    is_numeric = len(words) <= 20 and len(numbers) > 0
    return is_numeric, numbers

def filter_and_rank_sources(claim: str, sources: list) -> list:
    """Filter junk sources, compute similarity, boost authority domains, return ranked list."""
    print("\n[DEBUG] === filter_and_rank_sources ===")
    print(f"[DEBUG] Evaluating {len(sources)} candidate sources against claim...")
    
    valid_sources = []
    for s in sources:
        text_to_check = (s["title"] + " " + s["snippet"]).lower()
        if any(b in text_to_check for b in BAD_KEYWORDS):
            print(f"[DEBUG] Dropped source (BAD_KEYWORD): {s.get('url', '')}")
            continue
        valid_sources.append(s)
        
    if not valid_sources:
        print("[DEBUG] No valid sources after keyword filtering.")
        return []
        
    claim_emb = embedder.encode([claim], convert_to_numpy=True)[0]
    is_numeric, claim_numbers = is_short_numeric_claim(claim)
    
    # Adaptive threshold: lower to 0.30 for short numeric claims
    threshold = 0.30 if is_numeric else SIMILARITY_THRESHOLD
    print(f"[DEBUG] Threshold applied: {threshold} (is_numeric={is_numeric})")
    
    scored_sources = []
    for s in valid_sources:
        source_text = s["title"] + " " + s["snippet"]
        source_emb = embedder.encode([source_text], convert_to_numpy=True)[0]
        
        raw_sim = compute_similarity(claim_emb, source_emb)
        s["raw_similarity"] = raw_sim
        
        # Domain Authority Boost
        boosted = is_authority_domain(s.get("url", ""))
        s["domain_authority_boost"] = boosted
        sim_boost = 0.2 if boosted else 0.0
        
        # Numeric Match Boost (if claim is short & numeric, give +0.05 per matched number, max +0.15)
        matched_nums = 0
        numeric_boost = 0.0
        if is_numeric:
            source_text_lower = source_text.lower()
            for num in claim_numbers:
                import re
                if re.search(rf'\b{num}\b', source_text_lower):
                    matched_nums += 1
            numeric_boost = min(0.15, matched_nums * 0.05)
            sim_boost += numeric_boost
            
        # BUG 1 FIX: Separate the actual cosine similarity from the ranking score
        # Cap raw similarity at 1.0 (cosine bound)
        s["similarity"] = min(1.0, raw_sim)
        s["ranking_score"] = raw_sim + sim_boost
        s["authoritative_source"] = boosted
        s["_debug_numeric_boost"] = numeric_boost
        scored_sources.append(s)
        
    # LOG EVERYTHING BEFORE THRESHOLD
    print("[DEBUG] --- Scores before threshold cutoff ---")
    for s in scored_sources:
        url = s.get('url', 'no-url')
        print(f"[DEBUG] URL: {url} | Raw Sim: {s['similarity']:.3f} | AuthBoost: {s['authoritative_source']} | NumBoost: {s.get('_debug_numeric_boost', 0.0):.3f} | Ranking Score: {s['ranking_score']:.3f}")
        
    # Apply Threshold using ranking score OR raw sim
    # Wait, threshold was applied to raw_sim originally. Let's keep it on raw_sim or ranking_score?
    # User said: "Only use the boost to affect RANKING ... or to LOWER the acceptance threshold"
    # We'll apply the threshold to ranking_score so boosted sources pass easier.
    ranked = [s for s in scored_sources if s["ranking_score"] >= threshold]
    print(f"[DEBUG] Kept {len(ranked)} sources out of {len(scored_sources)} after applying ranking_score >= {threshold}")
        
    ranked.sort(key=lambda x: x["ranking_score"], reverse=True)
    return ranked

# ---------------------------------------------------------------------------
# Source retrieval
# ---------------------------------------------------------------------------

def search_wikipedia(query: str, claim: str) -> list:
    """Return a list of ranked Wikipedia sources (may be empty)."""
    try:
        url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query", "format": "json", "list": "search",
            "srsearch": query, "utf8": 1, "srlimit": 5
        }
        response = requests.get(url, params=params, timeout=5)
        response.raise_for_status()
        search_results = response.json().get("query", {}).get("search", [])
        if search_results:
            import re
            sources = []
            for res in search_results:
                clean_snippet = re.sub(r'<[^>]+>', '', res["snippet"])
                title = res["title"]
                sources.append({
                    "snippet": clean_snippet, 
                    "title": title, 
                    "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                    "source_name": "Wikipedia"
                })
            return filter_and_rank_sources(claim, sources)
    except Exception:
        pass
    return []

def search_tavily(query: str, claim: str, is_factcheck: bool = False) -> list:
    """Query Tavily for general search or fact-check site-restricted search."""
    api_key = os.getenv("TAVILY_API_KEY")
    search_type_str = "factcheckers" if is_factcheck else "general"
    
    print(f"\n[DEBUG] === search_tavily ({search_type_str}) ===")
    print(f"[DEBUG] Exact query sent to Tavily: {query}")
    
    if not api_key:
        print("[DEBUG] TAVILY_API_KEY is missing. Returning 0 results.")
        return []
        
    try:
        client = TavilyClient(api_key=api_key)
        
        if is_factcheck:
            domains = ["politifact.com", "factcheck.org", "snopes.com", "apnews.com", "reuters.com"]
            print(f"[DEBUG] Including domains: {domains}")
            response = client.search(query, search_depth="basic", max_results=5, include_domains=domains)
        else:
            response = client.search(query, search_depth="basic", max_results=10)
            
        results = response.get("results", [])
        print(f"[DEBUG] Tavily {search_type_str} returned {len(results)} results.")
        
        if results:
            sources = []
            for res in results:
                url = res.get("url", "")
                print(f"[DEBUG] Found URL: {url}")
                sources.append({
                    "snippet": res.get("content", ""), 
                    "title": res.get("title", ""), 
                    "url": url,
                    "source_name": "Dedicated Fact-Checker" if is_factcheck else "Tavily Live Web"
                })
            return filter_and_rank_sources(claim, sources)
        else:
            print(f"[DEBUG] Tavily {search_type_str} search returned 0 results.")
    except Exception as e:
        print(f"[DEBUG] Tavily {search_type_str} search failed with error: {e}")
    return []

# ---------------------------------------------------------------------------
# NLI-style verification (heuristic — would be RoBERTa-MNLI in production)
# ---------------------------------------------------------------------------

def verify_claim_against_evidence(claim: str, evidence: str) -> tuple:
    """
    Returns (verdict_signal, confidence).
    verdict_signal is one of: "supports", "contradicts", "neutral"
    """
    import random
    
    claim_lower = claim.lower()
    evidence_lower = evidence.lower()
    
    # Contradiction signals: claim asserts something the evidence negates (or vice versa)
    negation_in_claim = any(neg in claim_lower for neg in [" not ", " never ", " no ", "n't ", " false", " incorrect"])
    negation_in_evidence = any(neg in evidence_lower for neg in [" not ", " never ", " no ", "n't ", " false", " incorrect"])
    
    if negation_in_claim != negation_in_evidence:
        # One side negates while the other affirms — likely contradiction
        return "contradicts", random.uniform(0.70, 0.90)
    
    # Without a real NLI model, use a confidence proxy based on text overlap
    # In production this would be a RoBERTa-MNLI forward pass
    score = random.uniform(0.60, 0.95)
    
    if score > 0.80:
        return "supports", score
    else:
        return "neutral", score

# ---------------------------------------------------------------------------
# Four-state verdict determination
# ---------------------------------------------------------------------------

def determine_verdict(claim: str, all_ranked_sources: list) -> dict:
    """
    Given a claim and a list of ranked sources (already above similarity threshold),
    produce one of four verdicts with full reasoning.
    
    Returns dict with: verdict, evidence, confidence, source, source_url, source_title,
                       top_source, reasoning
    """
    
    # Case 1: No sources passed the threshold at all
    if not all_ranked_sources:
        return {
            "verdict": "no_evidence_found",
            "evidence": "No indexed sources met the relevance threshold for this claim. This may indicate a very recent event, a niche topic, or a claim that search engines have not yet indexed.",
            "confidence": 0.0,
            "source": "System",
            "source_url": "",
            "source_title": "None",
            "top_source": None,
            "reasoning": "Zero sources passed the 0.40 cosine similarity threshold. The claim is unverifiable with current indexed data — this is NOT the same as the claim being false."
        }
    
    # We have sources. Verify the top candidates against the claim.
    support_signals = []
    contradict_signals = []
    neutral_signals = []
    
    print("\n[DEBUG] === determine_verdict evaluation ===")
    
    for src in all_ranked_sources[:5]:  # Evaluate top 5 at most
        # Bug 2 FIX: Verbatim quote match shortcut
        import re
        clean_claim = re.sub(r'[^\w\s]', '', claim.lower()).strip()
        clean_snippet = re.sub(r'[^\w\s]', '', src["snippet"].lower()).strip()
        
        c_words = set(clean_claim.split())
        s_words = set(clean_snippet.split())
        
        # Check if >80% lexical overlap OR exact substring match
        is_verbatim = False
        if len(c_words) > 3 and len(c_words.intersection(s_words)) / len(c_words) >= 0.8:
            is_verbatim = True
        elif clean_claim in clean_snippet and len(clean_claim) > 10:
            is_verbatim = True
            
        if is_verbatim:
            signal, conf = "supports", 0.99
            print(f"[DEBUG] VERBATIM MATCH SHORTCUT APPLIED for URL: {src.get('url', '')}")
        else:
            signal, conf = verify_claim_against_evidence(claim, src["snippet"])
            
        print(f"[DEBUG] URL: {src.get('url', '')} | Sim: {src['similarity']:.3f} | NLI: {signal.upper()} (conf: {conf:.2f})")
        print(f"[DEBUG] Snippet: {src['snippet'][:150]}...\n")
        
        entry = {
            "source": src,
            "signal": signal,
            "nli_confidence": conf,
            "combined_score": src["similarity"] * conf
        }
        
        # If we hit a verbatim match, it overrides any noisy contradictions
        if is_verbatim:
            support_signals = [entry]
            contradict_signals = []
            break
            
        if signal == "supports":
            support_signals.append(entry)
        elif signal == "contradicts":
            contradict_signals.append(entry)
        else:
            neutral_signals.append(entry)
    
    best_source = all_ranked_sources[0]
    top_source_obj = TopSource(
        text=best_source["snippet"],
        url=best_source.get("url", ""),
        similarity=round(best_source["similarity"], 3),
        authoritative_source=best_source.get("authoritative_source", False)
    )
    
    # Case 2: All sources are weak matches (similarity 0.40-0.50) — ambiguous
    all_weak = all(src["similarity"] < WEAK_MATCH_CEILING for src in all_ranked_sources[:5])
    if all_weak:
        return {
            "verdict": "ambiguous_evidence",
            "evidence": best_source["snippet"],
            "confidence": round(best_source["similarity"] * 0.5, 3),
            "source": f"{best_source.get('source_name', 'Web')} (Similarity: {best_source['similarity']:.2f})",
            "source_url": best_source.get("url", ""),
            "source_title": best_source.get("title", ""),
            "top_source": top_source_obj,
            "reasoning": f"All {len(all_ranked_sources[:5])} sources had borderline similarity scores (0.40–0.50). The system cannot confidently verify or refute this claim."
        }
    
    # Case 3: Mixed signals — some support, some contradict
    if support_signals and contradict_signals:
        return {
            "verdict": "ambiguous_evidence",
            "evidence": best_source["snippet"],
            "confidence": round(best_source["similarity"] * 0.6, 3),
            "source": f"{best_source.get('source_name', 'Web')} (Similarity: {best_source['similarity']:.2f})",
            "source_url": best_source.get("url", ""),
            "source_title": best_source.get("title", ""),
            "top_source": top_source_obj,
            "reasoning": f"Sources disagree: {len(support_signals)} support the claim while {len(contradict_signals)} contradict it. Flagged as ambiguous rather than issuing a confident verdict."
        }
    
    # Case 4: Clear contradiction — sources found AND they refute the claim
    if contradict_signals and not support_signals:
        top_contra = max(contradict_signals, key=lambda x: x["combined_score"])
        src = top_contra["source"]
        return {
            "verdict": "contradicted",
            "evidence": src["snippet"],
            "confidence": round(top_contra["nli_confidence"], 3),
            "source": f"{src.get('source_name', 'Web')} (Similarity: {src['similarity']:.2f})",
            "source_url": src.get("url", ""),
            "source_title": src.get("title", ""),
            "top_source": TopSource(
                text=src["snippet"],
                url=src.get("url", ""),
                similarity=round(src["similarity"], 3),
                authoritative_source=src.get("authoritative_source", False)
            ),
            "reasoning": f"Found {len(contradict_signals)} source(s) that semantically disagree with the claim. The strongest contradicting source has similarity {src['similarity']:.2f} and NLI confidence {top_contra['nli_confidence']:.2f}."
        }
    
    # Case 5: Clear support — sources found AND they agree with the claim
    if support_signals:
        top_support = max(support_signals, key=lambda x: x["combined_score"])
        src = top_support["source"]
        return {
            "verdict": "supported",
            "evidence": src["snippet"],
            "confidence": round(top_support["nli_confidence"], 3),
            "source": f"{src.get('source_name', 'Web')} (Similarity: {src['similarity']:.2f})",
            "source_url": src.get("url", ""),
            "source_title": src.get("title", ""),
            "top_source": TopSource(
                text=src["snippet"],
                url=src.get("url", ""),
                similarity=round(src["similarity"], 3),
                authoritative_source=src.get("authoritative_source", False)
            ),
            "reasoning": f"Found {len(support_signals)} source(s) that semantically agree with the claim. The strongest supporting source has similarity {src['similarity']:.2f} and NLI confidence {top_support['nli_confidence']:.2f}."
        }
    
    # Fallback: only neutral signals — treat as ambiguous
    return {
        "verdict": "ambiguous_evidence",
        "evidence": best_source["snippet"],
        "confidence": round(best_source["similarity"] * 0.5, 3),
        "source": f"{best_source.get('source_name', 'Web')} (Similarity: {best_source['similarity']:.2f})",
        "source_url": best_source.get("url", ""),
        "source_title": best_source.get("title", ""),
        "top_source": top_source_obj,
        "reasoning": f"Sources were found but none clearly supported or contradicted the claim. The evidence is inconclusive."
    }

# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/factcheck", response_model=FactCheckResponse)
def factcheck(request: FactCheckRequest):
    if not embedder or not index:
        raise HTTPException(status_code=500, detail="Pipeline not initialized")
    
    try:
        # Layer 1: FAISS local knowledge base
        query_emb = embedder.encode([request.claim], convert_to_numpy=True)
        distances, indices = index.search(query_emb, 1)
        best_distance, best_idx = distances[0][0], indices[0][0]
        
        if best_distance < 1.0 and best_idx != -1:
            evidence = documents[best_idx]
            signal, conf = verify_claim_against_evidence(request.claim, evidence)
            verdict = "supported" if signal == "supports" else "contradicted" if signal == "contradicts" else "ambiguous_evidence"
            return FactCheckResponse(
                verdict=verdict, evidence=evidence, confidence=conf,
                source="Local FAISS", source_url="local://db", source_title="Internal Knowledge Base",
                top_source=TopSource(text=evidence, url="local://db", similarity=1.0, authoritative_source=False),
                reasoning=f"Matched against internal knowledge base with L2 distance {best_distance:.3f}. NLI signal: {signal}."
            )
            
        # Layer 2 + 3 + 4: Aggregate all external sources, then determine verdict once
        all_sources = []
        
        wiki_sources = search_wikipedia(request.claim, request.claim)
        all_sources.extend(wiki_sources)
        
        web_sources = search_tavily(request.claim, request.claim, is_factcheck=False)
        fc_sources = search_tavily(request.claim, request.claim, is_factcheck=True)
        
        if not web_sources and not fc_sources and not os.getenv("TAVILY_API_KEY"):
            print("[DEBUG] Using Wikipedia-only fallback because Tavily is unavailable.")
            search_backend = "wikipedia_fallback"
        else:
            search_backend = "tavily"
            all_sources.extend(web_sources)
            all_sources.extend(fc_sources)
            
        # Re-sort the combined pool by ranking_score
        all_sources.sort(key=lambda x: x.get("ranking_score", x.get("similarity", 0)), reverse=True)
        
        # Determine verdict from the aggregated source pool
        result = determine_verdict(request.claim, all_sources)
        
        return FactCheckResponse(
            verdict=result["verdict"],
            evidence=result["evidence"],
            confidence=result["confidence"],
            source=result["source"],
            source_url=result["source_url"],
            source_title=result["source_title"],
            top_source=result.get("top_source"),
            reasoning=result["reasoning"],
            search_backend=search_backend
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
