import os
import re
from typing import List
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import asynccontextmanager
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "claimcheck_distilbert")

model = None
tokenizer = None
USE_FALLBACK = False

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer, USE_FALLBACK
    try:
        if os.path.exists(MODEL_DIR) and os.listdir(MODEL_DIR):
            print(f"Loading fine-tuned DistilBERT from {MODEL_DIR}...")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
            model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        else:
            print(f"Warning: Fine-tuned model not found in {MODEL_DIR}. Loading base distilbert for fallback.")
            tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
            model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
            USE_FALLBACK = True
        
        model.eval()
        if torch.cuda.is_available():
            model.to("cuda")
    except Exception as e:
        print(f"Error loading model during startup: {e}")
    yield
    model = None
    tokenizer = None

app = FastAPI(title="ClaimCheck Service", version="1.0.0", lifespan=lifespan)

class Segment(BaseModel):
    text: str
    start: float
    end: float

class ClassificationResponse(BaseModel):
    checkworthy: bool
    confidence: float
    start: float
    end: float

class BatchClassificationResponse(BaseModel):
    results: List[ClassificationResponse]

def is_opinion_or_belief(text: str) -> bool:
    lower_text = text.lower().strip()
    opinion_phrases = [
        "i think", "i believe", "in my opinion", "we should", "these things are",
        "it seems", "i feel", "what the president has asked", "what i want to do",
        "i hope", "my guess", "i suppose", "probably", "perhaps",
        "we will", "we are going to", "i predict", "it is my belief", 
        "i strongly believe", "my perspective", "i would argue", 
        "wouldn't it be", "don't you think", "we're going to keep",
        "i'm convinced", "it feels like", "if you ask me"
    ]
    for phrase in opinion_phrases:
        if lower_text.startswith(phrase) or f" {phrase} " in lower_text:
            return True
    return False

def heuristic_checkworthy(text: str) -> tuple:
    """
    Fallback classifier when no fine-tuned model is available.
    Uses structural and lexical patterns to detect factual assertions.
    Returns (is_checkworthy: bool, confidence: float).
    """
    lower = text.lower().strip()
    
    # Skip very short fragments (less than 5 words)
    if len(lower.split()) < 5:
        return False, 0.2
    
    score = 0.0
    
    # Pattern 1: Contains numbers, percentages, statistics
    if re.search(r'\d+[\.,]?\d*\s*(%|percent|billion|million|thousand|trillion|dollar|pound|euro)', lower):
        score += 0.35
    elif re.search(r'\d{2,}', lower):
        score += 0.15
    
    # Pattern 2: Temporal factual references (dates, years, "in 2024", "last year")
    if re.search(r'(in \d{4}|since \d{4}|last (year|month|week|decade)|first time|never before|history)', lower):
        score += 0.25
    
    # Pattern 3: Named entities — proper nouns (capitalized words in original text)
    proper_nouns = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
    if len(proper_nouns) >= 2:
        score += 0.2
    elif len(proper_nouns) >= 1:
        score += 0.1
    
    # Pattern 4: Superlatives and absolute claims
    if re.search(r'(most|largest|smallest|highest|lowest|best|worst|first|only|every|all|none|no one|never|always)', lower):
        score += 0.2
    
    # Pattern 5: Causal / factual assertion language
    if re.search(r'(has (been|done|caused|led)|is (the|a)|was (the|a)|are (the|more)|were|according to|data shows|studies show|research)', lower):
        score += 0.2
    
    # Pattern 6: Comparative claims
    if re.search(r'(more than|less than|greater|fewer|higher|lower|compared to|versus|than any)', lower):
        score += 0.2
    
    # Pattern 7: Definitive verb structures ("X did Y", "X has Y")
    if re.search(r'(has|have|had|did|does|do|made|signed|passed|created|built|launched|announced|won|lost|defeated|killed|saved)', lower):
        score += 0.1
    
    # Clamp to [0, 1]
    confidence = min(1.0, score)
    is_checkworthy = confidence >= 0.35
    
    return is_checkworthy, round(confidence, 3)

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/classify", response_model=ClassificationResponse)
def classify(segment: Segment):
    if not model or not tokenizer:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        if is_opinion_or_belief(segment.text):
            return ClassificationResponse(checkworthy=False, confidence=0.85, start=segment.start, end=segment.end)
        
        if USE_FALLBACK:
            checkworthy, confidence = heuristic_checkworthy(segment.text)
            return ClassificationResponse(checkworthy=checkworthy, confidence=confidence, start=segment.start, end=segment.end)
            
        inputs = tokenizer(segment.text, return_tensors="pt", truncation=True, padding=True, max_length=128)
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
        prob_checkworthy = probs[0][1].item()
        checkworthy = prob_checkworthy >= 0.5
        
        return ClassificationResponse(
            checkworthy=checkworthy,
            confidence=prob_checkworthy,
            start=segment.start,
            end=segment.end
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/classify-batch", response_model=BatchClassificationResponse)
def classify_batch(segments: List[Segment]):
    if not model or not tokenizer:
        raise HTTPException(status_code=500, detail="Model not loaded")
    if not segments:
        return BatchClassificationResponse(results=[])
        
    try:
        results = []
        
        if USE_FALLBACK:
            for seg in segments:
                if is_opinion_or_belief(seg.text):
                    results.append(ClassificationResponse(checkworthy=False, confidence=0.92, start=seg.start, end=seg.end))
                else:
                    checkworthy, confidence = heuristic_checkworthy(seg.text)
                    results.append(ClassificationResponse(checkworthy=checkworthy, confidence=confidence, start=seg.start, end=seg.end))
            return BatchClassificationResponse(results=results)
        
        texts = [seg.text for seg in segments]
        inputs = tokenizer(texts, return_tensors="pt", truncation=True, padding=True, max_length=128)
        
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
        for i, seg in enumerate(segments):
            if is_opinion_or_belief(seg.text):
                checkworthy = False
                confidence = 0.92
            else:
                prob_checkworthy = probs[i][1].item()
                checkworthy = prob_checkworthy >= 0.5
                confidence = prob_checkworthy
                
            results.append(ClassificationResponse(
                checkworthy=checkworthy,
                confidence=confidence,
                start=seg.start,
                end=seg.end
            ))
            
        return BatchClassificationResponse(results=results)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
