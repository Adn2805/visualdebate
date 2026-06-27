import pandas as pd
import numpy as np
from typing import List, Optional, Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import json

app = FastAPI(title="VisualDebate Scoring Service", version="2.0.0")

# ---------------------------------------------------------------------------
# Penalty weights — documented reasoning for each verdict state
# ---------------------------------------------------------------------------
# 
# "supported"          →  0.0  The claim is backed by evidence. No penalty.
# "contradicted"       → -20.0 * confidence  The claim is actively refuted by
#                         a reliable source. This is the ONLY case representing
#                         an actual false claim, so it carries the heaviest weight.
# "ambiguous_evidence"  → -3.0  Sources were found but they disagree with each
#                         other or all have borderline similarity. Genuine
#                         uncertainty should not be treated as guilt, but it
#                         does indicate the speaker is making hard-to-verify
#                         statements, so a small penalty is appropriate.
# "no_evidence_found"   → -1.0  Zero sources passed the similarity threshold.
#                         This commonly happens with breaking news, niche claims,
#                         or very recent events. It is NOT the same as being
#                         contradicted — the claim might be perfectly true, the
#                         internet just hasn't indexed it yet. Near-zero penalty.
# ---------------------------------------------------------------------------

PENALTY_SUPPORTED = 0.0
PENALTY_CONTRADICTED = -20.0      # Multiplied by NLI confidence
PENALTY_AMBIGUOUS = -3.0          # Flat — system itself isn't confident
PENALTY_NO_EVIDENCE = -1.0        # Flat — absence of evidence ≠ evidence of absence

class Highlight(BaseModel):
    start: float
    end: float
    text: str
    segment_score: float
    running_score: float
    reason: str

class Breakdown(BaseModel):
    claim_quality: float
    evidence_support: float
    logical_consistency: float
    final_credibility: float

class ScoreResponse(BaseModel):
    status: str
    message: str
    timeline: List[dict]
    overall_score: Optional[float]
    breakdown: Optional[Breakdown]
    highlighted_moments: List[Highlight]
    chart_base64: str

class ScoreRequest(BaseModel):
    segments: List[dict]

@app.get("/health")
def health_check(): return {"status": "ok"}

@app.post("/score", response_model=ScoreResponse)
def compute_score(request: ScoreRequest):
    segments = request.segments
    if not segments: raise HTTPException(status_code=400, detail="No segments provided.")
        
    has_claims = any(seg.get('checkworthy') for seg in segments)
    has_fallacies = any(seg.get('fallacy') and seg['fallacy'] != 'No Fallacy' for seg in segments)
    
    if not has_claims and not has_fallacies:
        return ScoreResponse(
            status="insufficient_signal",
            message="No factual claims or fallacies were detected in this transcript — score may not be meaningful.",
            timeline=[], overall_score=None, breakdown=None, highlighted_moments=[], chart_base64=""
        )

    claims_found = 0
    supported_claims = 0
    no_evidence_claims = 0
    ambiguous_claims = 0
    contradicted_claims = 0
    fallacies_found = 0
    total_penalties = 0.0

    for seg in segments:
        fallacy = seg.get('fallacy', 'No Fallacy')
        if fallacy and fallacy != 'No Fallacy':
            fallacies_found += 1
            
        if seg.get('checkworthy'):
            claims_found += 1
            v = seg.get('fact_check_verdict')
            if v == "supported": supported_claims += 1
            elif v == "contradicted": contradicted_claims += 1
            elif v == "ambiguous_evidence": ambiguous_claims += 1
            elif v == "no_evidence_found": no_evidence_claims += 1

    df = pd.DataFrame(segments)
    
    df['fallacy_penalty'] = df.apply(lambda r: -10.0 * r.get('fallacy_confidence', 1.0) if (r.get('fallacy') and r.get('fallacy') != 'No Fallacy') else 0.0, axis=1)
    
    def factcheck_modifier(row):
        if not row.get('checkworthy'): return 0.0
        v = row.get('fact_check_verdict')
        c = row.get('fact_check_confidence', 1.0)
        
        if v == "contradicted": return PENALTY_CONTRADICTED * c
        elif v == "ambiguous_evidence": return PENALTY_AMBIGUOUS
        elif v == "no_evidence_found": return PENALTY_NO_EVIDENCE
        elif v == "supported": return PENALTY_SUPPORTED
        return 0.0
        
    df['factcheck_modifier'] = df.apply(factcheck_modifier, axis=1)
    df['segment_score'] = (100 + df['fallacy_penalty'] + df['factcheck_modifier']).clip(0, 100)
    
    running_scores = []
    current_score = 100.0
    for _, row in df.iterrows():
        impact = row['fallacy_penalty'] + row['factcheck_modifier']
        if impact < 0: 
            current_score += impact
            total_penalties += abs(impact)
        elif impact > 0: 
            current_score += (100 - current_score) * 0.1
        current_score = max(0, min(100, current_score))
        running_scores.append(current_score)
        
    df['running_score'] = running_scores
    df['delta'] = df['running_score'].diff().fillna(0)
    overall_score = df['running_score'].iloc[-1] if not df.empty else 100.0
    
    # Calculate Breakdown Sub-scores
    #
    # claim_quality: penalizes ambiguous/no-evidence claims lightly
    claim_quality = max(0.0, 100.0 - (no_evidence_claims * 1) - (ambiguous_claims * 2))
    
    # evidence_support: ratio of how many claims had actual supporting evidence
    # Only supported claims count fully; ambiguous counts as 0.25
    if claims_found == 0:
        evidence_support = 100.0
    else:
        evidence_support = max(0.0, ((supported_claims + 0.25 * ambiguous_claims) / claims_found) * 100.0)
    
    logical_consistency = max(0.0, 100.0 - (fallacies_found * 10))
    breakdown = Breakdown(
        claim_quality=claim_quality,
        evidence_support=evidence_support,
        logical_consistency=logical_consistency,
        final_credibility=overall_score
    )

    window = min(5, len(df))
    df['rolling_mean'] = df['delta'].rolling(window=window, min_periods=1).mean()
    df['rolling_std'] = df['delta'].rolling(window=window, min_periods=1).std().fillna(0)
    df['is_highlight'] = df['delta'] < -2.0
    
    highlights = []
    for _, row in df[df['is_highlight']].iterrows():
        if row['delta'] >= 0: continue
        parts = []
        if row.get('fallacy') and row['fallacy'] != "No Fallacy": parts.append(f"Logical Fallacy ({row['fallacy']})")
        
        v = row.get('fact_check_verdict')
        if v == "contradicted": parts.append("Contradicted Claim")
        elif v == "ambiguous_evidence": parts.append("Ambiguous Evidence")
        
        reason = " and ".join(parts) if parts else "Credibility drop"
        highlights.append(Highlight(start=row['start'], end=row['end'], text=row['text'], segment_score=row['segment_score'], running_score=row['running_score'], reason=reason))
        
    plt.figure(figsize=(10, 5))
    plt.plot(df['start'], df['running_score'], label="Running Credibility", color='#1f77b4', linewidth=2)
    plt.fill_between(df['start'], df['running_score'], 0, color='#1f77b4', alpha=0.1)
    
    f_df = df[(df['fallacy'].notnull()) & (df['fallacy'] != "No Fallacy")]
    if not f_df.empty: plt.scatter(f_df['start'], f_df['running_score'], color='#ff7f0e', marker='x', s=100, label="Fallacy Detected", zorder=5)
        
    if 'fact_check_verdict' in df.columns:
        fc_df = df[df['fact_check_verdict'] == "contradicted"]
        if not fc_df.empty: plt.scatter(fc_df['start'], fc_df['running_score'], color='#d62728', marker='v', s=100, label="Contradicted Claim", zorder=6)
            
        amb_df = df[df['fact_check_verdict'] == "ambiguous_evidence"]
        if not amb_df.empty: plt.scatter(amb_df['start'], amb_df['running_score'], color='#F59E0B', marker='D', s=80, label="Ambiguous Evidence", zorder=7)

        ne_df = df[df['fact_check_verdict'] == "no_evidence_found"]
        if not ne_df.empty: plt.scatter(ne_df['start'], ne_df['running_score'], color='#94A3B8', marker='s', s=60, label="No Evidence Found", zorder=8)

    plt.title("VisualDebate: Real-Time Credibility Timeline")
    plt.xlabel("Timeline (seconds)")
    plt.ylabel("Credibility Score (0-100)")
    plt.ylim(0, 105)
    plt.legend(loc="lower left")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120)
    plt.close()
    buf.seek(0)
    
    return ScoreResponse(
        status="success", message="Credibility analysis completed.",
        timeline=df.drop(columns=['rolling_mean', 'rolling_std', 'is_highlight'], errors='ignore').to_dict(orient='records'),
        overall_score=overall_score, breakdown=breakdown, highlighted_moments=highlights,
        chart_base64=base64.b64encode(buf.read()).decode('utf-8')
    )
