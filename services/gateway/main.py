import os
import asyncio
import httpx
import time
from typing import List, Dict, Any, Optional, Literal
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl, validator
import statistics

app = FastAPI(title="VisualDebate API Gateway")

# Configure CORS securely
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:8501")
ALLOWED_ORIGINS = [
    FRONTEND_URL,
    "http://localhost:3000",
    "http://localhost:8501"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

INGESTION_URL = os.getenv("INGESTION_URL", "http://ingestion:8000")
CLAIMCHECK_URL = os.getenv("CLAIMCHECK_URL", "http://claimcheck:8001")
NLU_URL = os.getenv("NLU_URL", "http://nlu:8002")
FACTCHECK_URL = os.getenv("FACTCHECK_URL", "http://factcheck:8003")
GENAI_URL = os.getenv("GENAI_URL", "http://genai:8004")
SCORING_URL = os.getenv("SCORING_URL", "http://scoring:8005")

# Simple in-memory rate limiting (max 5 requests per minute per IP)
_rate_limit_store = {}
def check_rate_limit(request: Request):
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    # clean up older than 60s
    _rate_limit_store[ip] = [t for t in _rate_limit_store.get(ip, []) if now - t < 60]
    if len(_rate_limit_store[ip]) >= 5:
        raise HTTPException(status_code=429, detail="Too many requests (max 5 per minute). Please try again later.")
    _rate_limit_store[ip].append(now)

class AnalyzeRequest(BaseModel):
    youtube_url: HttpUrl
    tone: Literal["formal", "casual", "socratic", "aggressive"] = "formal"

    @validator("youtube_url")
    def validate_youtube_url(cls, v):
        domain = v.host.lower() if v.host else ""
        if not (domain.endswith("youtube.com") or domain == "youtu.be"):
            raise ValueError("URL must be a valid YouTube link (youtube.com or youtu.be).")
        return str(v)

@app.get("/health")
def health_check(): return {"status": "ok", "service": "gateway"}

async def orchestrate_pipeline(transcript_data: dict, tone: str):
    transcript = transcript_data.get("transcript", [])
    analysis_status = transcript_data.get("analysis_status", "success")
    
    if analysis_status == "TRANSCRIPT_LANGUAGE_MISMATCH":
        return {
            "title": transcript_data.get("title", "Unknown Source"),
            "duration": transcript_data.get("duration", 0.0),
            "source": transcript_data.get("source", "unknown"),
            "detected_language": transcript_data.get("detected_language", {"code": "en", "confidence": 1.0, "forced": False}),
            "transcription_quality": transcript_data.get("transcription_quality", "low_confidence"),
            "timeline": [],
            "overall_score": None,
            "highlighted_moments": [],
            "chart_base64": "",
            "status": "aborted",
            "message": "Transcript validation failed due to language mismatch.",
            "analysis_status": analysis_status
        }
        
    if not transcript: raise HTTPException(status_code=400, detail="No transcript extracted from source.")

    confidences = {
        "transcription": 0.95 if transcript_data.get("transcription_quality") == "high_confidence" else 0.60,
        "language": transcript_data.get("detected_language", {}).get("confidence", 1.0),
        "claim_classifier": [],
        "evidence": []
    }

    async with httpx.AsyncClient(timeout=600.0) as client:
        try:
            claim_task = client.post(f"{CLAIMCHECK_URL}/classify-batch", json=transcript)
            nlu_task = client.post(f"{NLU_URL}/analyze-batch", json=transcript)
            claim_resp, nlu_resp = await asyncio.gather(claim_task, nlu_task)
            claim_resp.raise_for_status()
            nlu_resp.raise_for_status()
            claim_results = claim_resp.json().get("results", [])
            nlu_results = nlu_resp.json().get("results", [])
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"ClaimCheck/NLU pipeline failure: {e}")

        for i, seg in enumerate(transcript):
            if i < len(claim_results):
                seg["checkworthy"] = claim_results[i]["checkworthy"]
                seg["claim_confidence"] = claim_results[i]["confidence"]
                confidences["claim_classifier"].append(seg["claim_confidence"])
            else:
                seg["checkworthy"] = False
                seg["claim_confidence"] = 0.0

            seg["fallacy"] = nlu_results[i]["fallacy"] if i < len(nlu_results) else "No Fallacy"
            seg["fallacy_confidence"] = nlu_results[i]["confidence"] if i < len(nlu_results) else 1.0
            seg["fallacy_explanation"] = nlu_results[i]["explanation"] if i < len(nlu_results) else ""
            seg["fact_check_verdict"] = None
            seg["fact_check_confidence"] = 0.0
            seg["fact_check_result"] = None
            seg["fact_check_metadata"] = None
            seg["rebuttal"] = None

        factcheck_tasks, factcheck_indices = [], []
        for i, seg in enumerate(transcript):
            if seg["checkworthy"]:
                factcheck_tasks.append(client.post(f"{FACTCHECK_URL}/factcheck", json={"claim": seg["text"], "start": seg["start"]}))
                factcheck_indices.append(i)
                
        if factcheck_tasks:
            fc_responses = await asyncio.gather(*factcheck_tasks, return_exceptions=True)
            for idx, resp in zip(factcheck_indices, fc_responses):
                if isinstance(resp, httpx.Response) and resp.status_code == 200:
                    fc_data = resp.json()
                    transcript[idx]["fact_check_verdict"] = fc_data["verdict"]
                    transcript[idx]["fact_check_confidence"] = fc_data["confidence"]
                    transcript[idx]["fact_check_result"] = fc_data["evidence"]
                    transcript[idx]["fact_check_reasoning"] = fc_data.get("reasoning", "")
                    transcript[idx]["fact_check_metadata"] = {
                        "source": fc_data["source"],
                        "url": fc_data["source_url"],
                        "title": fc_data["source_title"]
                    }
                    confidences["evidence"].append(1.0)
                else:
                    confidences["evidence"].append(0.0)

        genai_tasks, genai_indices = [], []
        for i, seg in enumerate(transcript):
            has_fallacy = seg["fallacy"] and seg["fallacy"] != "No Fallacy"
            has_fc = seg["fact_check_verdict"] is not None
            if has_fallacy or has_fc:
                payload = {
                    "claim": seg["text"], "fallacy_type": seg["fallacy"],
                    "fact_check_result": seg["fact_check_result"] or "No specific evidence available.",
                    "verdict": seg["fact_check_verdict"] or "unverifiable", "tone": tone
                }
                genai_tasks.append(client.post(f"{GENAI_URL}/rebuttal", json=payload))
                genai_indices.append(i)
                
        if genai_tasks:
            genai_responses = await asyncio.gather(*genai_tasks, return_exceptions=True)
            for idx, resp in zip(genai_indices, genai_responses):
                if isinstance(resp, httpx.Response) and resp.status_code == 200:
                    transcript[idx]["rebuttal"] = resp.json().get("rebuttal")

        try:
            score_resp = await client.post(f"{SCORING_URL}/score", json={"segments": transcript})
            score_resp.raise_for_status()
            score_data = score_resp.json()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Scoring pipeline failure: {e}")

        # Finalize confidences
        avg_claim = statistics.mean(confidences["claim_classifier"]) if confidences["claim_classifier"] else 1.0
        avg_ev = statistics.mean(confidences["evidence"]) if confidences["evidence"] else 1.0
        overall_conf = (confidences["transcription"] + confidences["language"] + avg_claim + avg_ev) / 4.0

        return {
            "title": transcript_data.get("title", "Unknown Source"),
            "duration": transcript_data.get("duration", 0.0),
            "source": transcript_data.get("source", "unknown"),
            "detected_language": transcript_data.get("detected_language", {"code": "en", "confidence": 1.0, "forced": False}),
            "transcription_quality": transcript_data.get("transcription_quality", "high_confidence"),
            "timeline": score_data.get("timeline", []),
            "overall_score": score_data.get("overall_score", 100.0),
            "breakdown": score_data.get("breakdown", {}),
            "confidences": {
                "transcription": confidences["transcription"],
                "language": confidences["language"],
                "claim_classifier": avg_claim,
                "evidence": avg_ev,
                "overall": overall_conf
            },
            "highlighted_moments": score_data.get("highlighted_moments", []),
            "chart_base64": score_data.get("chart_base64", ""),
            "status": score_data.get("status", "success"),
            "message": score_data.get("message", ""),
            "analysis_status": analysis_status
        }

@app.post("/analyze", dependencies=[Depends(check_rate_limit)])
async def analyze_youtube(request: AnalyzeRequest):
    async with httpx.AsyncClient(timeout=600.0) as client:
        try:
            ingest_resp = await client.post(f"{INGESTION_URL}/ingest/youtube", json={"url": request.youtube_url})
            ingest_resp.raise_for_status()
            transcript_data = ingest_resp.json()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Ingestion (YouTube) failure: {e}")
    return await orchestrate_pipeline(transcript_data, request.tone)

@app.post("/analyze/upload", dependencies=[Depends(check_rate_limit)])
async def analyze_upload(file: UploadFile = File(...), tone: Literal["formal", "casual", "socratic", "aggressive"] = Form("formal")):
    async with httpx.AsyncClient(timeout=600.0) as client:
        try:
            files = {'file': (file.filename, await file.read(), file.content_type)}
            ingest_resp = await client.post(f"{INGESTION_URL}/ingest/upload", files=files)
            ingest_resp.raise_for_status()
            transcript_data = ingest_resp.json()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Ingestion (Upload) failure: {e}")
    return await orchestrate_pipeline(transcript_data, tone)
