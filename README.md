# VisualDebate

VisualDebate is a real-time argument fact-checking and fallacy-detection pipeline. It ingests speech, filters for factual claims, detects logical fallacies via NLU, cross-references facts via local RAG architectures, and generates pedagogical AI rebuttals, combining all metrics into a mathematical credibility timeline.

## Scope & Novelty (Project Philosophy)
- **Deliberate Exclusions**: I deliberately did NOT include deepfake/voice-authenticity detection or facial-emotion-based deception scoring. Deepfake fusion detection is a heavily saturated subfield (AVFF, AV-Lip-Sync+, DeepCheck), and facial emotion is not a validated scientific proxy for honesty.
- **Academic Grounding**: Fallacy classification (LOGIC dataset), RAG fact-checking, and claim-worthiness detection (CheckThat!) are established tasks in NLP. I am not claiming to invent these base model architectures.
- **The True Contribution**: Systems engineering. This project flawlessly fuses four normally-separate, intensive research pipelines into a robust microservices orchestration tool that accepts an arbitrary YouTube link—captioned or not—and produces a live, visually explained credibility timeline.

## Architecture Orchestration

```mermaid
graph TD
    UI[Streamlit Frontend] -->|POST /analyze| GW[API Gateway]
    
    GW -->|1. Fetch/Whisper| ING[Ingestion Service]
    ING -->|Timestamped Transcript| GW
    
    GW -->|2a. Batch Array| CC[ClaimCheck Service DistilBERT]
    GW -->|2b. Batch Array| NLU[NLU Service Fallacy BERT]
    
    CC -->|Only checkworthy=true| FC[FactCheck Service RAG/FAISS]
    FC -->|Evidence + Verdict| GW
    NLU -->|Fallacy Types| GW
    
    GW -->|If Fallacy OR Fact-Check| GEN[GenAI Service Mistral-7B]
    GEN -->|Tone-Adjusted Rebuttals| GW
    
    GW -->|Full Unified Timeline| SCORE[Scoring Service]
    SCORE -->|Timeline + Outlier Chart| GW
    
    GW -->|JSON Result Dashboard| UI
```

## Quick Start (Docker Compose)
1. Ensure Docker is running.
2. Download the LLM (optional): place `mistral-7b-instruct-v0.2.Q4_K_M.gguf` in `services/genai_service/models/` (the system will use a robust dummy fallback if missing so tests won't crash).
3. **Configure Search Backend**: The fact-check service relies on the [Tavily API](https://app.tavily.com/) for reliable web retrieval (DuckDuckGo scraping is unofficial and often blocked). 
   - Sign up for a free account at Tavily.com (1,000 free searches/month).
   - Get your API key (`tvly-...`) from your dashboard.
   - Create a `.env` file in the project root directory and add: `TAVILY_API_KEY=tvly-your_key_here`.
4. Run the stack:
   ```bash
   docker-compose up --build
   ```
4. Access the UI at `http://localhost:8501`.

## Try It!
1. Open the UI.
2. Paste a YouTube link. Try one with captions and one without to see the **faster-whisper** fallback trigger silently.
3. Watch the pipeline orchestrate. It will algorithmically drop neutral/conversational segments to save compute, flag fallacies, and provide polite generative rebuttals alongside the running credibility chart.

## Kubernetes Deployment & Autoscaling
This project includes full K8s manifests optimized for Minikube.
1. Start Minikube: `minikube start --cpus 4 --memory 8192`
2. Enable Metrics: `minikube addons enable metrics-server` (required for HPA)
3. Deploy stack: `kubectl apply -f kubernetes/`
4. **Demo Autoscaling**: The `claimcheck` and `nlu` services are the primary bottlenecks during large transcript ingests. They possess HorizontalPodAutoscalers configured to automatically scale `1 -> 5` pods at `70% CPU` utilization.
   Watch them scale live under load:
   ```bash
   kubectl get hpa -w
   ```
