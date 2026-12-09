
Hybrid Natural Language Understanding

## Objective

Implement a robust NLU engine capable of identifying
user intents, laboratory test mentions, appointment
dates and times, corrections, negation and preparation
related follow-up questions.

## Architecture

The implementation combines:

- Google Gemini structured output generation
- Few-shot prompt engineering
- Pydantic schema validation
- Rule-based offline NLU
- Automatic API failure recovery
- Deterministic date and time validation
- Integration with TF-IDF laboratory test retrieval

The UnderstandingPipeline provides a stateless
interface for the dialogue management component.

## Evaluation Results

| Metric | Result |
|---|---:|
| Evaluation cases | 30 |
| Execution success | 100% |
| Intent accuracy | 100% |
| Entity exact match | 96.67% |
| Overall exact match | 96.67% |
| Entity precision | 97.67% |
| Entity recall | 97.67% |
| Entity F1 | 97.67% |
| Average latency | 1848.06 ms |
| Median latency | 1232.13 ms |
| Gemini executions | 18 |
| Offline fallback executions | 12 |
| Fallback rate | 40% |
| Reported tokens | 72428 |
| Cumulative regression tests | 587 passed |

## Reliability

All 30 evaluation requests completed successfully.

An earlier hybrid demonstration also recovered
successfully from 12 simulated API and structured
output failures.

The appointment validation demonstration achieved
100% status accuracy across 15 scenarios.

## Limitations

- The evaluation dataset is small and developer-created.
- Some cases resemble prompt and development examples.
- Strict expression matching may penalize equivalent
  expressions.
- Schema validation does not guarantee semantic accuracy.
- External API availability and latency may vary.
- Offline extraction supports limited English patterns.
- Appointment validation does not verify actual laboratory
  availability.
- The pipeline does not maintain conversation state.

## Handover

Entry point:

    src.understanding_pipeline.UnderstandingPipeline

Main method:

    understand(message, reference_datetime=None)

The output includes intent, extracted entities,
retrieved test information, source citation,
appointment validation and clarification requirements.

Conversation persistence and state transitions
are handled by Member 3.

## Reproduction

    python -m pytest tests/ -v
    python -m src.evaluate_nlu --mode hybrid
    python -m src.evaluate_nlu --mode offline

## Evidence

- evidence/nlu_hybrid_evaluation.csv
- evidence/nlu_hybrid_metrics.json
- evidence/member2_hybrid_nlu_demo.txt
- evidence/member2_appointment_validation_demo.txt
- evidence/member2_understanding_pipeline_regression.txt
