import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../services')))

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from nlu_service.main import app, FALLACY_CLASSES

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()

@patch('nlu_service.main.torch.no_grad')
@patch('nlu_service.main.model')
@patch('nlu_service.main.tokenizer')
def test_analyze_single(mock_tokenizer, mock_model, mock_no_grad):
    mock_tokenizer.return_value = {"input_ids": "dummy"}
    
    class MockOutput:
        logits = "mock_logits"
    mock_model.return_value = MockOutput()
    
    with patch('nlu_service.main.torch.nn.functional.softmax') as mock_softmax:
        import torch
        # Shape simulating [batch_size, num_classes] (14 classes)
        probs = [0.0] * 14
        probs[1] = 0.94 # Ad Hominem (index 1)
        mock_softmax.return_value = torch.tensor([probs])
        
        payload = {
            "text": "You are completely unqualified to speak on this.",
            "start": 12.4,
            "end": 16.1
        }
        response = client.post("/analyze", json=payload)
        
        assert response.status_code == 200
        data = response.json()
        assert data["fallacy"] == "Ad Hominem"
        assert data["confidence"] == pytest.approx(0.94)
        assert data["explanation"] == "Attacks the character or motive of the person rather than the argument."
        assert data["start"] == 12.4
        assert data["end"] == 16.1

@patch('nlu_service.main.torch.no_grad')
@patch('nlu_service.main.model')
@patch('nlu_service.main.tokenizer')
def test_analyze_batch_with_thresholding(mock_tokenizer, mock_model, mock_no_grad):
    mock_tokenizer.return_value = {"input_ids": "dummy_batch"}
    
    class MockOutput:
        logits = "mock_logits"
    mock_model.return_value = MockOutput()
    
    with patch('nlu_service.main.torch.nn.functional.softmax') as mock_softmax:
        import torch
        # Batch of 2
        probs1 = [0.0] * 14
        probs1[2] = 0.88 # Straw Man
        
        probs2 = [0.0] * 14
        probs2[5] = 0.12 # Slippery Slope, but extremely low confidence
        
        mock_softmax.return_value = torch.tensor([probs1, probs2])
        
        payload = [
            {"text": "So you're saying we should just ban all cars?", "start": 0.0, "end": 2.0},
            {"text": "I think we should improve public transport.", "start": 2.0, "end": 4.0}
        ]
        
        response = client.post("/analyze-batch", json=payload)
        
        assert response.status_code == 200
        data = response.json()
        assert len(data["results"]) == 2
        
        assert data["results"][0]["fallacy"] == "Straw Man"
        assert data["results"][0]["confidence"] == pytest.approx(0.88)
        
        # Threshold logic check: Low confidence should reset to "No Fallacy" and 1.0 confidence
        assert data["results"][1]["fallacy"] == "No Fallacy"
        assert data["results"][1]["confidence"] == 1.0
