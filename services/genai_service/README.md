# GenAI Service (NLG Rebuttals)

This service loads a quantized local LLM to generate polite, context-aware rebuttals (Natural Language Generation). Its instructions and context window are populated entirely by the evidence fetched in the upstream FactCheck service, effectively preventing uncontrolled hallucination.

## Hardware Requirements & Setup
This service utilizes `llama-cpp-python` to run GGUF quantized models entirely locally, meaning no OpenAI API keys are required and user speech data remains perfectly private.

- **Target Model**: `Mistral-7B-Instruct-v0.2.Q4_K_M.gguf` (4-bit quantization).
- **RAM**: Minimum 8GB system RAM required (4.3GB model + FastAPI overhead). 
- **GPU**: Optional, but recommended. `llama-cpp-python` will automatically offload computational layers to CUDA or Apple Metal if the environment is compiled with GPU support.

To execute the true generative engine (rather than the dummy fallback), download the GGUF file from HuggingFace and place it securely at:
`services/genai_service/models/mistral-7b-instruct-v0.2.Q4_K_M.gguf`

## Prompt Engineering & Configurable Tones
The pipeline strictly binds the LLM instructions to the `fact_check_result` context. The user can customize the system output tone:
- `formal`: Academic, professional.
- `casual`: Accessible, friendly.
- `socratic`: Guides the user to discover the flaw via pedagogical questions.
