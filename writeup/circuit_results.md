# Circuit Tracing for Tool-Use Routing: Experiment Results

Generated: 2026-03-26 19:17

## 1. Experimental Design

2x2 factorial design:
- **A**: Tool schema present + tool-appropriate question (should call tool)
- **B**: Tool schema present + tool-inappropriate question (should NOT call tool)
- **C**: Tool schema absent + tool-appropriate question
- **D**: Tool schema absent + tool-inappropriate question

Routing signal = A vs B (same schema, different behavior).
Schema-encoding signal = A vs C (same question, schema varies).

## 2. Models

| Model | Layers | Transcoder Source | VRAM Peak |
|-------|--------|-------------------|-----------|
| Llama-3.2-1B-Instruct | 16 | mntss/transcoder-Llama-3.2-1B (131k) | 4.9 GB |
| Gemma-2-2B-IT | 26 | GemmaScope (16k) | 8.0 GB |

## 3. Llama-3.2-1B-Instruct Results

### Attribution Graphs
- Condition A graphs: 20
- Condition B graphs: 20
- Mean replacement score (A): 0.330
- Mean completeness score (A): 0.782
- A: tool-call first token: 20/20
- B: tool-call first token: 19/20

### Routing Features (A minus B)

**universal_features_thresh_0.8**: 4 features
  - L5 (31% depth) feat=123550 in 20/20 A-graphs
  - L12 (75% depth) feat=35211 in 20/20 A-graphs
  - L9 (56% depth) feat=21191 in 17/20 A-graphs
  - L8 (50% depth) feat=58088 in 16/20 A-graphs

**routing_features_thresh_0.5**: 12 features
  - L14 (88% depth) feat=48159 in 11/20 A-graphs
  - L9 (56% depth) feat=112139 in 10/20 A-graphs
  - L14 (88% depth) feat=4765 in 7/20 A-graphs
  - L9 (56% depth) feat=64626 in 5/20 A-graphs
  - L13 (81% depth) feat=93979 in 4/20 A-graphs

**routing_features_thresh_0.3**: 1 features
  - L14 (88% depth) feat=98565 in 17/20 A-graphs

### Causal Validation (Feature Suppression)

| Layer | Depth | Feature | Flip Rate |
|-------|-------|---------|-----------|
| 5 | 31% | 123550 | 100% (5/5) |
| 12 | 75% | 35211 | 100% (5/5) |
| 9 | 56% | 21191 | 100% (5/5) |
| 8 | 50% | 58088 | 100% (5/5) |
| 14 | 88% | 48159 | 100% (5/5) |
| 9 | 56% | 112139 | 100% (5/5) |
| 14 | 88% | 4765 | 100% (5/5) |
| 9 | 56% | 64626 | 100% (5/5) |
| 13 | 81% | 93979 | 100% (5/5) |
| 12 | 75% | 6978 | 100% (5/5) |
| 7 | 44% | 28774 | 100% (5/5) |
| 10 | 62% | 29407 | 100% (5/5) |

### Circuit Structure

- Systematic nodes: 74
- Systematic edges: 50
  - L3:1582 -> L6:23403 freq=38/20
  - L3:1582 -> L8:117193 freq=38/20
  - L3:1582 -> L10:21218 freq=38/20
  - L3:1582 -> L11:61974 freq=38/20
  - L3:1582 -> L12:20831 freq=38/20

### Feature Interpretation

See auto_interpretation.txt for full details.

## 3. Gemma-2-2B-IT Results

### Attribution Graphs
- Condition A graphs: 20
- Condition B graphs: 20
- Mean replacement score (A): 0.503
- Mean completeness score (A): 0.820
- A: tool-call first token: 19/20
- B: tool-call first token: 18/20

### Routing Features (A minus B)

**universal_features_thresh_0.8**: 0 features

**routing_features_thresh_0.5**: 0 features

**routing_features_thresh_0.3**: 1 features
  - L22 (85% depth) feat=11832 in 9/20 A-graphs

### Feature Interpretation

See auto_interpretation.txt for full details.

## 4. Key Findings

### Three-Stage Routing Circuit (Llama-3.2-1B)

| Stage | Depth | Feature | Function |
|-------|-------|---------|----------|
| 1. Detection | 31% | L5:123550 | Numerical content detector |
| 2. Recognition | 56% | L9:64626 | JSON/tool format detection |
| 2. Recognition | 56% | L9:112139 | Instructional content |
| 2. Recognition | 56% | L9:21191 | Arithmetic operations |
| 3. Routing | 75% | L12:4256 | Tool/API usage + uncertainty |
| 3. Routing | 88% | L14:4765 | **Capability uncertainty** |

### Capability-Uncertainty Feature (L14 feat 4765)

Fires strongest on expressions of uncertainty:
- "I'm not sure how to calculate compound interest" (+1.97)
- "Can you explain quantum computing?" (+1.87)
- "I need to verify the boiling point of mercury" (+1.87)

### Gemma-2-2B: No Routing Circuit

Only 1 feature survives tight pruning (L21 feat 6198 = 'here' detector).
Gemma does shallow pattern completion, not routing computation.
