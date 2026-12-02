# Agent Evaluation Report

- Model: `deepseek-flash`
- Embedding: `disabled (BM25 retrieval)`
- Cases: `2`
- Pass rate: `100%`
- Average score: `92.50`
- Evidence F1@K: `50.00%`
- Average latency: `3776 ms`

## Scores

| Case | Category | Score | Pass | Latency | Task | Evidence F1@K | Trajectory | Judge correctness |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| workflow_event_orchestration | factual | 93.48 | yes | 2968 ms | 1.00 | 0.50 | 1.00 | 5/5 |
| context_window_distinction | comparison | 91.52 | yes | 4585 ms | 1.00 | 0.50 | 1.00 | 5/5 |

## Failure Analysis

All cases passed.
