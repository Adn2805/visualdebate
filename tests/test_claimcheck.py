import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../services')))

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from claimcheck_service.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()

@patch('claimcheck_service.main.torch.no_grad')
@patch('claimcheck_service.main.model')
@patch('claimcheck_service.main.tokenizer')
def test_classify_single(mock_tokenizer, mock_model, mock_no_grad):
    # Mock tokenizer output
    mock_tokenizer.return_value = {"input_ids": "dummy"}
    
    # Mock model output to simulate a softmax returning [0.1, 0.9] -> checkworthy=True
    class MockOutput:
        logits = "mock_logits"
    mock_model.return_value = MockOutput()
    
    with patch('claimcheck_service.main.torch.nn.functional.softmax') as mock_softmax:
        import torch
        # Shape simulating [batch_size, num_classes]
        mock_softmax.return_value = torch.tensor([[0.1, 0.9]])
        
        payload = {
            "text": "The earth is 4.5 billion years old.",
            "start": 12.4,
            "end": 16.1
        }
        response = client.post("/classify", json=payload)
        
        assert response.status_code == 200
        data = response.json()
        assert data["checkworthy"] is True
        # Using pytest.approx due to floating point representations
        assert data["confidence"] == pytest.approx(0.9)
        assert data["start"] == 12.4
        assert data["end"] == 16.1

@patch('claimcheck_service.main.torch.no_grad')
@patch('claimcheck_service.main.model')
@patch('claimcheck_service.main.tokenizer')
def test_classify_batch(mock_tokenizer, mock_model, mock_no_grad):
    # Mock tokenizer output
    mock_tokenizer.return_value = {"input_ids": "dummy_batch"}
    
    # Mock model output
    class MockOutput:
        logits = "mock_logits"
    mock_model.return_value = MockOutput()
    
    with patch('claimcheck_service.main.torch.nn.functional.softmax') as mock_softmax:
        import torch
        # Simulating 2 elements in batch:
        # First element: [0.1, 0.9] -> True (0.9)
        # Second element: [0.8, 0.2] -> False (0.2)
        mock_softmax.return_value = torch.tensor([[0.1, 0.9], [0.8, 0.2]])
        
        payload = [
            {"text": "The earth is 4.5 billion years old.", "start": 0.0, "end": 2.0},
            {"text": "I really love pizza.", "start": 2.0, "end": 4.0}
        ]
        
        response = client.post("/classify-batch", json=payload)
        
        assert response.status_code == 200
        data = response.json()
        assert len(data["results"]) == 2
        
        assert data["results"][0]["checkworthy"] is True
        assert data["results"][0]["confidence"] == pytest.approx(0.9)
        
        assert data["results"][1]["checkworthy"] is False
        assert data["results"][1]["confidence"] == pytest.approx(0.2)
