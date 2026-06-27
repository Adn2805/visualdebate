import os
from typing import List
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import asynccontextmanager
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "fallacy_bert")

FALLACY_CLASSES = [
    "No Fallacy", "Ad Hominem", "Straw Man", "False Dichotomy", 
    "Appeal to Authority", "Slippery Slope", "Hasty Generalization", 
    "Red Herring", "Circular Reasoning", "Appeal to Emotion", 
    "Bandwagon", "False Cause", "Anecdotal", "Equivocation"
]

# Provide static reasoning explanations since BERT is a classifier, not an NLG model.
FALLACY_EXPLANATIONS = {
    "No Fallacy": "No logical fallacy detected in this segment.",
    "Ad Hominem": "Attacks the character or motive of the person rather than the argument.",
    "Straw Man": "Misrepresents an opponent's argument to make it easier to attack.",
    "False Dichotomy": "Presents only two options when more actually exist.",
    "Appeal to Authority": "Claims something is true because an 'expert' or authority said so, without considering evidence.",
    "Slippery Slope": "Asserts that a relatively small first step leads to a chain of related events culminating in some significant effect.",
    "Hasty Generalization": "Draws a broad conclusion from a small or unrepresentative sample.",
    "Red Herring": "Introduces an irrelevant topic to divert attention from the original issue.",
    "Circular Reasoning": "The conclusion of an argument is used as a premise of that same argument.",
    "Appeal to Emotion": "Manipulates emotions in order to win an argument, especially in the absence of factual evidence.",
    "Bandwagon": "Appeals to the popularity of an idea as the primary reason for accepting it.",
    "False Cause": "Presumes that a real or perceived relationship between things means that one is the cause of the other.",
    "Anecdotal": "Uses a personal experience or an isolated example instead of a valid argument.",
    "Equivocation": "Uses a key term or phrase in an ambiguous way, shifting meaning mid-argument."
}

model = None
tokenizer = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer
    try:
        if os.path.exists(MODEL_DIR) and os.listdir(MODEL_DIR):
            print(f"Loading fine-tuned BERT from {MODEL_DIR}...")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
            model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        else:
            print(f"Warning: Fine-tuned model not found in {MODEL_DIR}. Loading base bert-base-uncased for fallback.")
            tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
            model = AutoModelForSequenceClassification.from_pretrained(
                "bert-base-uncased", 
                num_labels=len(FALLACY_CLASSES),
                id2label={str(i): c for i, c in enumerate(FALLACY_CLASSES)},
                label2id={c: i for i, c in enumerate(FALLACY_CLASSES)}
            )
        
        model.eval()
        if torch.cuda.is_available():
            model.to("cuda")
    except Exception as e:
        print(f"Error loading model during startup: {e}")
    yield
    # Cleanup
    model = None
    tokenizer = None

app = FastAPI(title="NLU Service (Fallacy Detection)", version="1.0.0", lifespan=lifespan)

class Segment(BaseModel):
    text: str
    start: float
    end: float

class FallacyResponse(BaseModel):
    fallacy: str
    confidence: float
    explanation: str
    start: float
    end: float

class BatchFallacyResponse(BaseModel):
    results: List[FallacyResponse]

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/analyze", response_model=FallacyResponse)
def analyze(segment: Segment):
    if not model or not tokenizer:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        inputs = tokenizer(segment.text, return_tensors="pt", truncation=True, padding=True, max_length=128)
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
        confidence, class_idx = torch.max(probs, dim=-1)
        fallacy = FALLACY_CLASSES[class_idx.item()]
        conf_val = confidence.item()
        
        # Threshold heuristic: low confidence predictions default to No Fallacy
        if conf_val < 0.35:
            fallacy = "No Fallacy"
            conf_val = 1.0
            
        return FallacyResponse(
            fallacy=fallacy,
            confidence=conf_val,
            explanation=FALLACY_EXPLANATIONS.get(fallacy, "Unknown fallacy."),
            start=segment.start,
            end=segment.end
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze-batch", response_model=BatchFallacyResponse)
def analyze_batch(segments: List[Segment]):
    if not model or not tokenizer:
        raise HTTPException(status_code=500, detail="Model not loaded")
    if not segments:
        return BatchFallacyResponse(results=[])
        
    try:
        texts = [seg.text for seg in segments]
        inputs = tokenizer(texts, return_tensors="pt", truncation=True, padding=True, max_length=128)
        
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
        confidences, class_indices = torch.max(probs, dim=-1)
        
        results = []
        for i, seg in enumerate(segments):
            conf = confidences[i].item()
            fallacy = FALLACY_CLASSES[class_indices[i].item()]
            
            if conf < 0.35:
                fallacy = "No Fallacy"
                conf = 1.0
                
            results.append(FallacyResponse(
                fallacy=fallacy,
                confidence=conf,
                explanation=FALLACY_EXPLANATIONS.get(fallacy, ""),
                start=seg.start,
                end=seg.end
            ))
            
        return BatchFallacyResponse(results=results)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
