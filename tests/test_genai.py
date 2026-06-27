import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../services')))

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from genai_service.main import app, format_prompt

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_prompt_formatting():
    from genai_service.main import RebuttalRequest
    req = RebuttalRequest(
        claim="Vaccines are microchips.",
        fallacy_type="Straw Man",
        fact_check_result="Vaccines do not contain microchips.",
        verdict="false",
        tone="socratic"
    )
    prompt = format_prompt(req)
    
    # Assert tone instructions mapped correctly
    assert "Ask guiding questions" in prompt 
    # Assert NLU fallacy context integrated properly
    assert "Straw Man" in prompt
    # Assert RAG evidence integrated properly
    assert "FALSE" in prompt
    assert "Vaccines do not contain microchips" in prompt

@patch('genai_service.main.llm')
def test_rebuttal_generation_mocked(mock_llm):
    # Mock the LLM text generation to return a standard choices structure
    mock_llm.return_value = {
        "choices": [
            {"text": " This is a mocked generated LLM rebuttal."}
        ]
    }
    
    payload = {
        "claim": "The sky is green.",
        "fact_check_result": "The sky is blue due to Rayleigh scattering.",
        "verdict": "false",
        "tone": "formal"
    }
    
    response = client.post("/rebuttal", json=payload)
    assert response.status_code == 200
    assert response.json()["rebuttal"] == "This is a mocked generated LLM rebuttal."

def test_fallback_logic_when_llm_missing():
    # Because 'llm' is None in tests (lifespan doesn't load model due to absence of GGUF file),
    # hitting the endpoint without patching 'mock_llm' will trigger the automatic fallback logic.
    payload = {
        "claim": "The sky is green.",
        "fact_check_result": "The sky is blue due to Rayleigh scattering.",
        "verdict": "false",
        "fallacy_type": "No Fallacy",
        "tone": "casual"
    }
    
    response = client.post("/rebuttal", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "Tone applied: Casual" in data["rebuttal"]
    assert "Actually, evidence shows" in data["rebuttal"]
    assert "Rayleigh scattering" in data["rebuttal"]
