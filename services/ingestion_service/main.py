import os
import re
import tempfile
import shutil
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.concurrency import asynccontextmanager
from pydantic import BaseModel
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi
from faster_whisper import WhisperModel
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0

whisper_model = None
transcript_cache = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

app = FastAPI(title="VisualDebate Ingestion Service", version="1.0.0", lifespan=lifespan)

def get_whisper_model():
    global whisper_model
    if whisper_model is None:
        print("Lazy loading Whisper model to prevent Uvicorn port blocking...")
        whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
    return whisper_model

class YouTubeRequest(BaseModel):
    url: str

class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str

class IngestionResponse(BaseModel):
    title: str
    duration: float
    transcript: List[TranscriptSegment]
    source: str
    detected_language: Dict[str, Any]
    transcription_quality: str
    analysis_status: str

def extract_video_id(url: str) -> str:
    pattern = r'(?:youtube\.com\/(?:[^\/]+\/.+\/|(?:v|e(?:mbed)?)\/|.*[?&]v=)|youtu\.be\/|youtube\.com\/shorts\/)([a-zA-Z0-9_-]{11})'
    match = re.search(pattern, url)
    if match:
        return match.group(1)
    raise ValueError("Invalid YouTube URL format")

def safe_detect(text: str) -> str:
    if not text or not text.strip(): return "unknown"
    try:
        return detect(text)
    except Exception:
        return "unknown"

def transcribe_audio_file(file_path: str, video_title: str) -> tuple:
    model = get_whisper_model()
    
    # Pass 1: Auto-detect language
    segments_gen, info = model.transcribe(file_path, word_timestamps=True, language=None, vad_filter=True)
    segments = list(segments_gen)
    
    forced = False
    confidence = getattr(info, "language_probability", 1.0)
    lang_code = getattr(info, "language", "en")
    
    # Retry condition: not english AND confidence < 0.80
    if lang_code != "en" and confidence < 0.80:
        print(f"Low language confidence ({confidence:.2f}) for detected language '{lang_code}'. Forcing English fallback.")
        forced = True
        segments_gen_forced, info_forced = model.transcribe(file_path, word_timestamps=True, language="en", condition_on_previous_text=False, vad_filter=True)
        segments_forced = list(segments_gen_forced)
        
        forced_confidence = getattr(info_forced, "language_probability", 1.0)
        
        # Keep whichever has higher confidence
        if forced_confidence > confidence:
            segments = segments_forced
            lang_code = getattr(info_forced, "language", "en")
            confidence = forced_confidence
        else:
            forced = False

    transcript = []
    current_text = ""
    current_start = -1.0
    for segment in segments:
        text = segment.text.strip()
        if not text: continue
        
        if current_start == -1.0:
            current_start = segment.start
            
        current_text += (" " if current_text else "") + text
        
        if current_text and re.search(r'[.!?]["\']?$', current_text):
            transcript.append(TranscriptSegment(
                start=current_start,
                end=segment.end,
                text=current_text.strip()
            ))
            current_text = ""
            current_start = -1.0
            
    if current_text:
        transcript.append(TranscriptSegment(
            start=current_start,
            end=segments[-1].end if segments else 0.0,
            text=current_text.strip()
        ))
        
    detected_language = {
        "code": lang_code,
        "confidence": confidence,
        "forced": forced
    }
    
    # Validation Stage
    title_lang = safe_detect(video_title)
    full_transcript_text = " ".join([seg.text for seg in transcript])
    transcript_lang = safe_detect(full_transcript_text)
    
    analysis_status = "success"
    transcription_quality = "high_confidence"
    
    if title_lang != "unknown" and transcript_lang != "unknown" and title_lang != transcript_lang:
        analysis_status = "TRANSCRIPT_LANGUAGE_MISMATCH"
        transcription_quality = "low_confidence"
    elif confidence < 0.80:
        transcription_quality = "low_confidence"
        
    return transcript, detected_language, transcription_quality, analysis_status

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/ingest/youtube", response_model=IngestionResponse)
def ingest_youtube(request: YouTubeRequest):
    try:
        video_id = extract_video_id(request.url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if video_id in transcript_cache:
        return transcript_cache[video_id]

    ydl_opts_meta = {'download': False, 'quiet': True, 'no_warnings': True}
    try:
        with yt_dlp.YoutubeDL(ydl_opts_meta) as ydl:
            info = ydl.extract_info(request.url, download=False)
            if not info:
                raise HTTPException(status_code=400, detail="Could not fetch metadata")
            title = info.get("title", "Unknown Title")
            duration = info.get("duration", 0.0)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch video metadata: {str(e)}")

    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
        transcript = []
        current_text = ""
        current_start = -1.0
        for t in transcript_list:
            text = t['text'].strip().replace("\n", " ")
            if not text: continue
            
            if current_start == -1.0:
                current_start = t['start']
                
            current_text += (" " if current_text else "") + text
            
            if current_text and re.search(r'[.!?]["\']?$', current_text):
                transcript.append(TranscriptSegment(
                    start=current_start,
                    end=t['start'] + t['duration'],
                    text=current_text.strip()
                ))
                current_text = ""
                current_start = -1.0
                
        if current_text:
            last_t = transcript_list[-1] if transcript_list else {'start': 0.0, 'duration': 0.0}
            transcript.append(TranscriptSegment(
                start=current_start,
                end=last_t['start'] + last_t['duration'],
                text=current_text.strip()
            ))
        response_data = IngestionResponse(
            title=title, duration=duration, transcript=transcript, source="captions",
            detected_language={"code": "en", "confidence": 1.0, "forced": False},
            transcription_quality="high_confidence", analysis_status="success"
        )
        transcript_cache[video_id] = response_data
        return response_data
    except Exception:
        pass

    temp_dir = tempfile.mkdtemp()
    try:
        ydl_opts_audio = {
            'format': 'bestaudio/best',
            'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'm4a'}],
            'outtmpl': os.path.join(temp_dir, 'audio.%(ext)s'),
            'quiet': True, 'no_warnings': True
        }
        with yt_dlp.YoutubeDL(ydl_opts_audio) as ydl:
            ydl.download([request.url])

        files = os.listdir(temp_dir)
        if not files: raise HTTPException(status_code=500, detail="Audio extraction failed")
        
        transcript, det_lang, t_qual, a_status = transcribe_audio_file(os.path.join(temp_dir, files[0]), title)

        response_data = IngestionResponse(
            title=title, duration=duration, transcript=transcript, source="whisper",
            detected_language=det_lang, transcription_quality=t_qual, analysis_status=a_status
        )
        transcript_cache[video_id] = response_data
        return response_data
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

@app.post("/ingest/upload", response_model=IngestionResponse)
def ingest_upload(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1] or ".tmp"
    temp_fd, temp_path = tempfile.mkstemp(suffix=ext)
    title = file.filename
    try:
        with os.fdopen(temp_fd, 'wb') as f:
            shutil.copyfileobj(file.file, f)
        transcript, det_lang, t_qual, a_status = transcribe_audio_file(temp_path, title)
        return IngestionResponse(
            title=title, duration=0.0, transcript=transcript, source="whisper",
            detected_language=det_lang, transcription_quality=t_qual, analysis_status=a_status
        )
    finally:
        if os.path.exists(temp_path): os.remove(temp_path)
