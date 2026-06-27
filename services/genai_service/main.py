import os
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import asynccontextmanager
from pydantic import BaseModel

try:
    from llama_cpp import Llama
    LLAMA_AVAILABLE = True
except ImportError:
    LLAMA_AVAILABLE = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Target 4-bit quantized Mistral-7B Instruct
MODEL_PATH = os.path.join(BASE_DIR, "models", "mistral-7b-instruct-v0.2.Q4_K_M.gguf")

llm = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm
    if LLAMA_AVAILABLE and os.path.exists(MODEL_PATH):
        try:
            print(f"Loading Mistral GGUF model from {MODEL_PATH}...")
            # n_ctx=2048 handles the rebuttal context window efficiently
            llm = Llama(model_path=MODEL_PATH, n_ctx=2048, n_threads=4, verbose=False)
            print("LLM loaded successfully.")
        except Exception as e:
            print(f"Error loading local LLM: {e}")
    else:
        print("===================================================================")
        print("WARNING: llama-cpp-python not installed or model file not found.")
        print(f"Please download Mistral-7B-Instruct-v0.2.Q4_K_M.gguf to:\n{MODEL_PATH}")
        print("Using dummy/fallback string generation for API availability.")
        print("===================================================================")
    yield
    llm = None

app = FastAPI(title="GenAI Service (Rebuttal Generation)", version="1.0.0", lifespan=lifespan)

class RebuttalRequest(BaseModel):
    claim: str
    fallacy_type: Optional[str] = None
    fact_check_result: str 
    verdict: str
    tone: str = "formal" # Configurable: formal, casual, socratic

class RebuttalResponse(BaseModel):
    rebuttal: str

def format_prompt(request: RebuttalRequest) -> str:
    # Tone mapping matrix
    tone_instructions = {
        "formal": "Maintain a highly professional, academic, and polite tone.",
        "casual": "Keep it friendly, accessible, and conversational like a helpful guide.",
        "socratic": "Ask guiding questions to lead the user to realize the flaw in their claim, rather than directly correcting them."
    }
    
    instruction = tone_instructions.get(request.tone.lower(), tone_instructions["formal"])
    
    # Strict Mistral Instruct formatting ([INST] ... [/INST])
    prompt = f"<s>[INST] You are a polite and helpful fact-checking assistant. {instruction}\n"
    prompt += f"The user made the following claim: '{request.claim}'\n"
    
    # Integrate NLU/Fallacy pipeline context if flagged
    if request.fallacy_type and request.fallacy_type != "No Fallacy":
        prompt += f"This claim was flagged for the logical fallacy: {request.fallacy_type}.\n"
        
    # Strictly bind LLM context to the upstream FAISS/RAG evidence to prevent pure hallucination
    prompt += f"Our fact-checking database returned the verdict '{request.verdict.upper()}' with the following evidence: '{request.fact_check_result}'\n"
    prompt += "Generate a concise 2 to 4 sentence rebuttal or counter-argument grounding your response exclusively in the provided evidence. [/INST]"
    
    return prompt

@app.get("/health")
def health_check():
    return {"status": "ok", "llm_loaded": llm is not None}

@app.post("/rebuttal", response_model=RebuttalResponse)
def generate_rebuttal(request: RebuttalRequest):
    if not llm:
        # Mock/Fallback logic if the 4GB GGUF isn't present, preventing crashes in CI/CD or local dev
        tone_str = f" [Tone applied: {request.tone.capitalize()}]"
        
        if request.verdict.lower() == "supported":
            dummy = f"This claim is fully supported by evidence: {request.fact_check_result}."
        elif request.verdict.lower() == "partially_supported":
            dummy = f"This claim is only partially supported. According to the evidence: {request.fact_check_result}."
        elif request.verdict.lower() == "contradicted":
            dummy = f"This claim is contradicted by the evidence: {request.fact_check_result}."
        elif request.verdict.lower() == "unverified":
            dummy = f"This claim cannot be verified as no matching evidence was found."
        else:
            dummy = f"It's difficult to completely verify the claim '{request.claim}'. Available information: {request.fact_check_result}."
        
        if request.fallacy_type and request.fallacy_type != "No Fallacy":
            dummy += f" Additionally, this relies on a '{request.fallacy_type}', which undermines the soundness of the argument."
            
        return RebuttalResponse(rebuttal=dummy + tone_str)
        
    try:
        # Live generation using llama.cpp
        prompt = format_prompt(request)
        output = llm(
            prompt,
            max_tokens=150,     # Prevent rambling
            temperature=0.3,    # Low temp for factual consistency
            stop=["</s>"]       # Mistral EOS token
        )
        rebuttal = output["choices"][0]["text"].strip()
        return RebuttalResponse(rebuttal=rebuttal)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM text generation failed: {str(e)}")
