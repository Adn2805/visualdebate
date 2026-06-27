import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../services')))

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
from ingestion_service.main import app, extract_video_id, TranscriptSegment

# We mock out the lifespan and WhisperModel load entirely since it happens locally inside main.py
client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()

def test_extract_video_id():
    assert extract_video_id("https://youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

@patch('ingestion_service.main.yt_dlp.YoutubeDL')
@patch('ingestion_service.main.YouTubeTranscriptApi.get_transcript')
def test_ingest_youtube_captions(mock_get_transcript, mock_ytdl):
    # Mock yt-dlp metadata
    mock_instance = MagicMock()
    mock_ytdl.return_value.__enter__.return_value = mock_instance
    mock_instance.extract_info.return_value = {
        "title": "Test Video Captions",
        "duration": 100.0,
        "id": "dQw4w9WgXcQ"
    }

    # Mock captions success
    mock_get_transcript.return_value = [
        {"start": 0.0, "duration": 5.0, "text": "Hello world from captions"}
    ]

    response = client.post("/ingest/youtube", json={"url": "https://youtube.com/watch?v=dQw4w9WgXcQ"})
    
    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "captions"
    assert data["title"] == "Test Video Captions"
    assert len(data["transcript"]) == 1
    assert data["transcript"][0]["text"] == "Hello world from captions"

def test_ingest_cache():
    # Cache should be populated from test_ingest_youtube_captions.
    # No mocks are defined here, meaning if the cache fails to hit, the real API will attempt and likely error/timeout.
    response = client.post("/ingest/youtube", json={"url": "https://youtube.com/watch?v=dQw4w9WgXcQ"})
    assert response.status_code == 200
    assert response.json()["source"] == "captions"

@patch('ingestion_service.main.yt_dlp.YoutubeDL')
@patch('ingestion_service.main.YouTubeTranscriptApi.get_transcript')
@patch('ingestion_service.main.transcribe_audio_file')
@patch('ingestion_service.main.os.path.exists')
@patch('ingestion_service.main.os.listdir')
def test_ingest_youtube_fallback(mock_listdir, mock_exists, mock_transcribe, mock_get_transcript, mock_ytdl):
    # Mock yt-dlp metadata & download
    mock_instance = MagicMock()
    mock_ytdl.return_value.__enter__.return_value = mock_instance
    mock_instance.extract_info.return_value = {
        "title": "Test Video Fallback",
        "duration": 120.0,
        "id": "no_caps_video"
    }

    # Mock captions failure to trigger fallback
    mock_get_transcript.side_effect = Exception("TranscriptsDisabled")

    # Mock file system checks to pass the download validation
    mock_exists.return_value = True
    
    # Mock Whisper output
    mock_transcribe.return_value = [
        TranscriptSegment(start=0.0, end=4.2, text="Whisper fallback text")
    ]

    response = client.post("/ingest/youtube", json={"url": "https://youtube.com/watch?v=no_caps_video"})
    
    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "whisper"
    assert data["title"] == "Test Video Fallback"
    assert len(data["transcript"]) == 1
    assert data["transcript"][0]["text"] == "Whisper fallback text"
    
    # Verify yt-dlp download was called exactly once with the requested URL
    mock_instance.download.assert_called_once_with(["https://youtube.com/watch?v=no_caps_video"])

@patch('ingestion_service.main.transcribe_audio_file')
def test_ingest_upload(mock_transcribe):
    # Mock Whisper output
    mock_transcribe.return_value = [
        TranscriptSegment(start=0.0, end=2.5, text="Uploaded whisper text")
    ]

    # Create dummy file bytes
    file_content = b"fake audio content"
    files = {"file": ("test_audio.m4a", file_content, "audio/mp4")}

    response = client.post("/ingest/upload", files=files)
    
    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "whisper"
    assert data["title"] == "test_audio.m4a"
    assert len(data["transcript"]) == 1
    assert data["transcript"][0]["text"] == "Uploaded whisper text"
