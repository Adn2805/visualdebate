import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../services')))

import pytest
from fastapi.testclient import TestClient
from scoring_service.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_score_timeline_neutral_segments():
    # Verify that neutral segments don't move the running score from 100
    payload = {
        "segments": [
            {
                "start": 0.0, "end": 2.0, "text": "Hello everyone.", 
                "checkworthy": False, "fallacy": "No Fallacy"
            },
            {
                "start": 2.0, "end": 4.0, "text": "Welcome to the debate.", 
                "checkworthy": False, "fallacy": "No Fallacy"
            }
        ]
    }
    response = client.post("/score", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["overall_score"] == 100.0
    for seg in data["timeline"]:
        assert seg["running_score"] == 100.0
        assert seg["segment_score"] == 100.0
        assert seg["delta"] == 0.0

def test_score_penalties_and_highlights():
    # Verify mathematically that the penalties apply correctly, bounds work, and highlights trigger
    payload = {
        "segments": [
            {
                "start": 0.0, "end": 2.0, "text": "Neutral.", 
                "checkworthy": False, "fallacy": "No Fallacy"
            },
            {
                "start": 2.0, "end": 4.0, "text": "You are stupid.", 
                "checkworthy": False, "fallacy": "Ad Hominem", "fallacy_confidence": 1.0
            },
            {
                "start": 4.0, "end": 6.0, "text": "The earth is flat.", 
                "checkworthy": True, "fallacy": "No Fallacy", 
                "fact_check_verdict": "false", "fact_check_confidence": 1.0
            }
        ]
    }
    response = client.post("/score", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    timeline = data["timeline"]
    
    # Seg 1: 100
    assert timeline[0]["running_score"] == 100.0
    
    # Seg 2: Ad Hominem = -40 => 60
    assert timeline[1]["running_score"] == 60.0
    assert timeline[1]["delta"] == -40.0
    
    # Seg 3: False Fact = -60 => 0 (bounded at zero)
    assert timeline[2]["running_score"] == 0.0
    assert timeline[2]["delta"] == -60.0
    
    assert data["overall_score"] == 0.0
    assert len(data["highlighted_moments"]) > 0
    
    # Validate Base64 chart was generated
    assert "chart_base64" in data
    assert data["chart_base64"].startswith("iVBORw0KGgo") # Standard Base64 PNG signature
