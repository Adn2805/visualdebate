# ClaimCheck Service

The ClaimCheck Service acts as an initial filtering stage in the VisualDebate architecture. It evaluates incoming transcript sentences to determine their "check-worthiness" — meaning, does this sentence assert a verifiable factual claim?

## Design Reasoning: Cost & Latency Optimization
In an average debate, speech, or video, the vast majority of spoken sentences are subjective opinions, rhetorical questions, conversational filler, or structural remarks. 

**This service represents a deliberate cost and latency optimization for the pipeline, not a standalone novelty feature.**

Executing a full Retrieval-Augmented Generation (RAG) query and LLM factual generation for *every single sentence* is an extreme waste of computational resources. Furthermore, fact-checking "unverifiable" content introduces massive noise and hallucinations into the final credibility score.

By placing a lightweight, fine-tuned **DistilBERT** classifier *before* the fact-checking stages, we achieve:
1. **Dramatically reduced latency:** Non-claims are discarded cheaply and instantly in batches.
2. **Massive cost savings:** We prevent wasted calls to the heavy RAG/LLM backend components.
3. **Higher precision:** The fact-checker is only ever invoked on sentences that genuinely assert a verifiable fact.

DistilBERT was deliberately chosen over larger models (like RoBERTa or the BERT used downstream for fallacy detection) because this component operates as a high-throughput gatekeeper; it needs to process thousands of sentences at maximum speed.

## Training the Model
To fine-tune the model using the CLEF CheckThat! or ClaimBuster check-worthiness datasets, run the included training script:
```bash
python train.py
```
This script will download the dataset, fine-tune DistilBERT, generate a Scikit-Learn `classification_report.txt`, plot a `confusion_matrix.png`, and automatically save the optimized weights to the `models/claimcheck_distilbert/` directory for the FastAPI service to use.
