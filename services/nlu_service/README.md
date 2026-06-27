# NLU Service (Fallacy Detection)

This service evaluates transcript segments to identify 14 different types of logical fallacies. Unlike the ClaimCheck service which filters strictly for factual claims, this service receives *all* transcript segments, because fallacies often exist in subjective opinions, rhetoric, and emotional appeals.

## Dataset Choice: LOGIC vs MAFALDA
For this phase, we explicitly selected the **LOGIC (Logical Fallacy Dataset by Jin et al., 2022)** over MAFALDA. 
- **Reasoning**: The LOGIC dataset provides cleaner, structured multi-class annotations directly tailored for standard transformer sequence classification (13-14 distinct classes mapped to text spans). MAFALDA, while comprehensive, often involves deeper structural and hierarchical argument parsing which is harder to map directly to a single `bert-base-uncased` classification head. LOGIC allows for a much more reliable out-of-the-box fine-tuning process for our microservice architecture.

## Honest F1 Expectations
**Important Note on SOTA Metrics:** 
Do not expect >90% macro-F1 on real-world multi-class logical fallacy detection. State-of-the-Art (SOTA) for detecting 14 logical fallacy classes using standard BERT architectures typically hovers around a **macro-F1 of 0.35 to 0.45**. 

Logical fallacies require complex contextual reasoning, external knowledge, and nuance that pure syntax-based transformers struggle with. Any project reporting 95% F1 on 14-class fallacy detection without massive LLMs or data leakage is likely fabricating numbers. This service serves as a probabilistic heuristic layer; predictions below a 35% confidence threshold correctly default to "No Fallacy" to minimize false positives and keep the UX clean.

## Training
To reproduce the fine-tuning on the LOGIC dataset:
```bash
python train.py
```
This produces the `classification_report.txt` and saves the optimized model to `models/fallacy_bert/`.
