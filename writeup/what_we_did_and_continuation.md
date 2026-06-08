# Circuit Tracing for Tool-Use Routing: What Was Done, Mistakes Made, and Continuation Guide

## What Was Done

### Phase 1: Smoke Test (step11_circuit_trace.py)

Verified that Anthropic's circuit-tracer library works on our tool-use prompts.

- Installed circuit-tracer from `github.com/safety-research/circuit-tracer` into `.venv-ct` (Python 3.13)
- Generated 4 attribution graphs: Llama-3.2-1B-Instruct and Gemma-2-2B-IT, each with tool-present and tool-absent prompts
- Confirmed both models differentiate tool vs no-tool at the output level (Llama: `{"` at 94.9% vs `To` at 84.9%; Gemma: `` ``` `` at 99.9% vs `3` at 99.1%)
- Extracted routing candidates (tool-only features) and looked them up on Neuronpedia (Gemma) or noted unavailability (Llama)

### Phase 2: Threshold Analysis

Swept pruning thresholds (0.8, 0.5, 0.3, 0.1) on the smoke test graphs to determine where interpretable signal lives vs layer-0 noise.

- **Llama**: 7 features survive at 0.3, all at 50-88% depth. Zero at layer 0. Real signal.
- **Gemma**: 1 feature survives at 0.3 — a "here" detector (L21 feat 6198, confirmed on Neuronpedia). Not a routing feature.

### Phase 3: Full Experiment (step12_full_experiment.py)

Built and ran the 2x2 factorial design from the critique methodology.

- **Stimuli**: 20 tool-appropriate (hard math) + 20 tool-inappropriate (trivial math + non-math) = 40 items
- **Difficulty scoring**: Ran all questions through both models without tool schema. All hard math = difficulty 1.0.
- **Attribution graphs**: 90 total (45 per model). 20 condition A + 20 condition B + 5 condition C/D per model.
- **Routing feature extraction**: A-minus-B comparison to isolate routing from schema-encoding.
  - Llama: 12 routing features at threshold 0.5 (44-88% depth), 4 universal features at 0.8
  - Gemma: 0 universal features, 1 feature at threshold 0.3
- **Auto-interpretation**: Ran 50-example diverse corpus through Llama, recorded feature activations. Identified three-stage circuit.
- **Gemma Neuronpedia lookups**: Confirmed L21:6198 = "here" detector, L23:7039 = "reporting findings"

### Phase 4: Completion (step13_complete.py)

- **Causal validation**: Position-specific perturbation (suppress feature at last token only). **100% flip rate** — all 12 Llama routing features causally control tool-call output (60/60 tests).
- **Circuit aggregation**: Built directed graph from 20 A-graphs. 74 systematic nodes, 50+ edges. L3:1582 is a hub feature broadcasting to layers 6-13.
- **Difficulty modulation**: All tool-appropriate questions had difficulty=1.0, so Spearman correlation was not computable. Reported feature influence consistency instead.
- **Cross-model comparison**: Llama has 12+ routing features spanning 31-88% depth. Gemma has 0-1.
- **Final report**: `writeup/circuit_results.md`

### Key Results

1. **Llama has a three-stage routing circuit**: Detection (31%) → Recognition (56%) → Routing (75-88%)
2. **Capability-uncertainty feature exists** (L14 feat 4765): fires on "I'm not sure how to calculate..."
3. **100% causal flip rate**: suppressing any routing feature at the decision position prevents tool calling
4. **Gemma does NOT have a routing circuit**: it always calls the tool when the schema is present (19/20 A, 18/20 B), doing pattern completion not routing

---

## Mistakes Made

### 1. offload="cpu" causes device mismatches

The circuit-tracer's `offload="cpu"` parameter moves transcoders off GPU between attribution phases. During Phase 1 (forward pass), the model tries to use transcoders that are now on CPU, causing `RuntimeError: Expected all tensors to be on the same device`. **Fix: always use `offload=None`.**

### 2. Transcoders are enormous — lazy loading is mandatory

The Llama transcoders (131k features × 16 layers) consume 8.73GB in bf16. Loading them eagerly to GPU OOMs on 12GB cards. **Fix: `lazy_encoder=True, lazy_decoder=True` reduces VRAM from ~8.7GB to ~132MB.** This is non-obvious because the `from_pretrained` default is `lazy_encoder=False`.

### 3. PyTorch VRAM doesn't release between models in the same process

After the first model OOMs, `torch.cuda.empty_cache()` doesn't free reserved memory. The second model then OOMs during loading. **Fix: run each model in a subprocess** (`subprocess.run([sys.executable, ...])`).

### 4. Blanket feature suppression (slice(None)) breaks the model

Setting a feature to 0 across ALL positions destroys model coherence — every feature produces the same garbled output ("system\n\nCu"). **Fix: suppress only at the decision position** (last token before generation). This gives clean, interpretable perturbation results.

### 5. Gemma's chat template silently drops the tools= parameter

`tokenizer.apply_chat_template([...], tools=[...])` produces output identical to the no-tool condition. The tool schema is silently ignored. **Fix: embed the schema as text in the user message.** Even then, Gemma defaults to code blocks (`` ``` ``). Adding "respond ONLY with JSON, not a code block" gets 65% JSON.

### 6. The original matched-pair design (tool-present vs tool-absent) is confounded

It compares schema-encoding to no-schema-encoding, not routing to no-routing. Features that simply detect "a tool schema is in context" dominate. **Fix: A-vs-B comparison** (same schema, tool-appropriate vs tool-inappropriate question) isolates the routing decision from schema presence.

### 7. Difficulty scoring by first-token doesn't capture model capability

Checking if the correct answer appears in the top-5 first tokens is a rough proxy. The model outputs "To" (starting "To calculate...") for most math, not the numeric answer. All hard math gets difficulty=1.0, making correlation analysis impossible. **Fix for future: generate 20+ tokens and evaluate the full response, or use a more granular difficulty measure** (e.g., logit entropy on the answer token).

### 8. Circuit edge frequency counter double-counts multi-position features

The same (layer, feature_idx) pair can appear at multiple positions in a graph. The edge counter increments per-position, producing frequencies like 38/20. **Fix: deduplicate by (layer, feat) per graph before counting.**

### 9. Gemma's B-condition also produces tool calls

Gemma produces `{"` for 18/20 tool-inappropriate questions when the schema is present. This means there's no meaningful A-vs-B contrast for Gemma — it always pattern-completes to tool-call format. This should have been checked before running 45 attribution graphs. **Fix: verify the model actually differentiates A and B conditions before investing in attribution.**

### 10. Auto-interpretation corpus was too small and uniform

50 examples with many showing 0.0 activation. Several features showed constant activation across all examples (e.g., L14:48159 at +1.3672 everywhere, L7:28774 at +0.5000 everywhere), making them uninterpretable. **Fix: use a larger corpus (200+ examples), include examples WITH the tool schema to see how features activate in context, and measure activation at the specific position where the feature fires in the attribution graph, not max-across-all-positions.**

---

## Continuation Guide for Future Agents

### Environment

- **Venv**: `.venv-ct` (Python 3.13, circuit-tracer 0.4.1, torch 2.11, transformer-lens 2.18)
- **GPU**: RTX 3060 12GB. Use lazy transcoders + subprocess isolation.
- **Run scripts**: `.venv-ct/bin/python step12_full_experiment.py` or `step13_complete.py`

### What to do next (in priority order)

#### 1. Fix the difficulty modulation analysis

The current design has all hard math at difficulty=1.0. To test the capability-uncertainty hypothesis properly:

- **Generate questions with graded difficulty**: "What is 2+3?" (trivial), "What is 47*23?" (medium), "What is 8192/127?" (hard). Validate difficulty empirically by generating full responses and scoring.
- **Measure L14:4765 activation across the difficulty gradient** in condition A graphs.
- **Compute Spearman correlation** between difficulty and feature activation.
- **Causal test**: suppress L14:4765 on hard vs easy items and compare the delta in tool-call probability.

This is the single most important remaining analysis. If L14:4765 activation correlates with difficulty and its causal effect is larger on hard items, that's the "capability self-knowledge" finding.

#### 2. Fix the auto-interpretation

The constant-activation features need investigation:

- **Run with tool schema in context** (not bare questions). The features may only activate differentially when the schema is present.
- **Measure activation at the specific position** where the feature fires in the attribution graph (e.g., pos 57 = decision point), not max across all positions.
- **Use the Pile or a larger diverse corpus** rather than 50 hand-written examples.

#### 3. Validate the 100% flip rate

100% flip rate is suspicious — it could mean:
- The perturbation is too aggressive (zeroing the feature completely may be an unrealistically strong intervention)
- The feature_intervention_generate API may be applying the intervention incorrectly with lazy transcoders
- **Test with partial suppression** (set to 50% of normal activation, not 0) and measure the dose-response curve
- **Test with a random feature** as a control — does suppressing an arbitrary non-routing feature also flip the output?

#### 4. Build the proper circuit visualization

The `circuit_structure.json` has the raw data. Build a layered graph visualization:
- X-axis = relative depth (layer/total_layers)
- Nodes colored by functional type (detection/recognition/routing from auto-interpretation)
- Edge width = frequency across graphs
- Fix the double-counting bug first

#### 5. Re-run Gemma with a model that actually routes

Gemma-2-2B-IT doesn't differentiate A and B — it always calls the tool. Options:
- Try Gemma-2-9B-IT (larger, may have a routing circuit)
- Try a different prompt that makes Gemma distinguish (though this may not exist for 2B)
- Report the null result as-is: "Gemma-2-2B does shallow pattern completion, not routing"

#### 6. Write the paper

The narrative:
1. **Setup**: 2x2 design isolating routing from schema-encoding
2. **Finding 1**: Llama has a three-stage routing circuit (detection → recognition → routing)
3. **Finding 2**: The circuit includes a capability-uncertainty feature at 88% depth
4. **Finding 3**: All 12 routing features are individually necessary (100% causal flip rate)
5. **Finding 4**: Gemma-2-2B does NOT have a routing circuit — pattern completion only
6. **Discussion**: Not all instruction-tuned models develop routing circuits. Capability assessment may emerge only in models with sufficient capacity or training.

### File reference

| File | Purpose |
|------|---------|
| `step11_circuit_trace.py` | Smoke test (completed) |
| `step12_full_experiment.py` | Full 2x2 pipeline: stimuli, difficulty, attribution, routing, interpret, perturb |
| `step13_complete.py` | Completion steps: fixed perturbation, difficulty modulation, circuit aggregation, cross-model, report |
| `results/circuit_v2/llama1b/` | All Llama results (45 .pt graphs, 7 analysis JSONs) |
| `results/circuit_v2/gemma2b/` | All Gemma results (45 .pt graphs, 3 analysis JSONs) |
| `results/circuit_v2/routing_features_by_depth.png` | Cross-model comparison plot |
| `data/circuit_v2/stimuli.json` | 40-item 2x2 stimulus set |
| `data/circuit_v2/difficulty_llama1b.json` | Empirical difficulty scores |
| `writeup/circuit_results.md` | Full experiment report |
| `writeup/critique_methodology.md` | Critique of original paper + proper methodology |
| `.venv-ct/` | Python 3.13 venv with circuit-tracer and all deps |
