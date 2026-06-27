# Scoring Service (Credibility Index)

This service computes the real-time credibility index across the video timeline, mathematically bridging the outputs from the `claimcheck`, `nlu`, and `factcheck` microservices into a cohesive, explainable score.

## Credibility Formula Design (Transparent & Explainable)
Unlike black-box AI scoring mechanisms, VisualDebate relies on a strictly transparent, cumulative delta scoring system to prevent bias.

**Baseline:** The video begins with a perfect credibility score of `100.0`.

**1. Fallacy Penalties (from NLU Service)**
Applies to *all* segments. If a logical fallacy is detected, points are deducted based on a predefined severity matrix, scaled by the model's confidence probability:
- **Severe** (Ad Hominem, Straw Man, Circular Reasoning, Red Herring): `-40 * confidence`
- **Moderate** (False Dichotomy, Slippery Slope, Hasty Generalization, False Cause, Bandwagon): `-30 * confidence`
- **Minor** (Anecdotal, Equivocation, Appeal to Emotion, Appeal to Authority): `-20 * confidence`

**2. Fact-Check Adjustments (from FactCheck Service)**
Applies *only* to segments flagged upstream as `checkworthy=true`.
- **False Verdict**: `-60 * confidence` (Massive penalty for demonstrably objective lies).
- **Unverifiable**: `-10 * confidence` (Slight penalty for making claims without available evidence).
- **True Verdict**: `+20 * confidence` (Bonus for factual accuracy, always capped at `100.0`).

**3. Neutral Segments (Crucial Optimization)**
Segments that are `checkworthy=false` and exhibit `No Fallacy` yield a delta of exactly `0.0`. **These segments do not move the cumulative credibility score.** This mathematically ensures that conversational filler, pleasantries, or structural transitions do not artificially inflate or deflate the speaker's rating over time.

## Statistical Highlighting
The service computes a rolling mean and rolling standard deviation (`pandas`/`scipy.stats`) across the timeline. It automatically flags "Highlighted Moments" whenever the credibility drops by more than **1.5 standard deviations** below the rolling average. This algorithmically pinpoints the exact timestamps where a speaker's argument collapses due to clustered fallacies or false claims.

## Outputs
- `POST /score`: Ingests the aggregate JSON from the Orchestration Gateway and returns the segment timeline array, the final overall score, the statistical highlights array, and a base64 encoded `matplotlib` chart visualizing the debate.
