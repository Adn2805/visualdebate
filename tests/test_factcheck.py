import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../services')))

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from factcheck_service.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

@patch('factcheck_service.main.embedder')
@patch('factcheck_service.main.index')
@patch('factcheck_service.main.documents', ["Dummy knowledge base entry."])
def test_factcheck_local_match(mock_index, mock_embedder):
    import numpy as np
    mock_embedder.encode.return_value = np.array([[0.1, 0.2]])
    # Simulate FAISS returning distance 0.1 (strong match < 1.0 threshold)
    mock_index.search.return_value = (np.array([[0.1]]), np.array([[0]]))
    
    payload = {"claim": "Dummy query", "start": 12.0}
    response = client.post("/factcheck", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "local_faiss"
    assert data["evidence"] == "Dummy knowledge base entry."
    # Verdict should be computed by heuristic, usually "true" or "unverifiable"
    assert data["verdict"] in ["true", "unverifiable", "false"]

@patch('factcheck_service.main.embedder')
@patch('factcheck_service.main.index')
@patch('factcheck_service.main.search_wikipedia')
def test_factcheck_wikipedia_fallback(mock_wiki, mock_index, mock_embedder):
    import numpy as np
    mock_embedder.encode.return_value = np.array([[0.1, 0.2]])
    # Simulate FAISS returning distance 5.0 (weak match -> triggers fallback)
    mock_index.search.return_value = (np.array([[5.0]]), np.array([[0]]))
    
    mock_wiki.return_value = "Wikipedia fallback text returned via API."
    
    payload = {"claim": "Unknown niche claim", "start": 15.0}
    response = client.post("/factcheck", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "wikipedia_fallback"
    assert data["evidence"] == "Wikipedia fallback text returned via API."
    assert data["verdict"] == "unverifiable" # Wikipedia returns unverifiable initially

@patch('factcheck_service.main.embedder')
@patch('factcheck_service.main.index')
@patch('factcheck_service.main.search_wikipedia')
def test_factcheck_no_match(mock_wiki, mock_index, mock_embedder):
    import numpy as np
    mock_embedder.encode.return_value = np.array([[0.1, 0.2]])
    mock_index.search.return_value = (np.array([[5.0]]), np.array([[0]]))
    
    # Simulate Wikipedia finding absolutely nothing
    mock_wiki.return_value = None
    
    payload = {"claim": "Gibberish XYZ", "start": 10.0}
    response = client.post("/factcheck", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "none"
    assert "No matching evidence" in data["evidence"]
