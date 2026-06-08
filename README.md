# Probe Method Comparison: which white-box monitor actually generalizes?

A head-to-head comparison of methods for reading a decision out of a frozen LLM's internals —
**linear probes vs. SAE-feature probes vs. attention probes vs. TF-IDF vs. zero/few-shot LLM
monitors** — on a tool-use *routing* task (will Llama-3.2-1B call a calculator, or answer
directly?), measured both in-distribution (ID) and out-of-distribution (OOD).

This is the experiment behind a recurring finding across my safety work: **a plain linear probe is
the white-box method that holds up. Fancier sparse-feature (SAE) probes look competitive
in-distribution and then collapse OOD.**

## Headline result (routing task)

| Method | ID g-mean² | ID AUC | OOD g-mean² | OOD AUC |
|---|---|---|---|---|
| Few-shot + confidence (LLM monitor) | 1.000 | 1.000 | **0.701** | **0.904** |
| Few-shot binary (LLM monitor) | 1.000 | 1.000 | 0.680 | 0.825 |
| **Linear probe** | 1.000 | 1.000 | 0.150 | **0.903** |
| Attention probe | 1.000 | 1.000 | 0.150 | 0.895 |
| **SAE probe** | 1.000 | 1.000 | **0.101** | **0.330** |
| Zero-shot LLM monitor | 0.050 | 0.913 | 0.425 | 0.859 |
| TF-IDF | 0.000 | 0.000 | 0.270 | 0.656 |

Two things to read off this table:

1. **SAE probes are the weakest white-box method.** Top-k sparse features latch onto
   domain-specific surface patterns (e.g. multi-digit-number detection for the calculator domain)
   that don't transfer — OOD AUC craters to **0.330** while the linear probe keeps **0.903**.
2. **The linear probe has the signal but not the threshold.** It keeps a high OOD *AUC* (0.903)
   but its *g-mean²* collapses to 0.150 — the representation generalizes, the decision boundary
   learned on one domain does not. With adaptive thresholding, white-box probes look like they
   could close most of the gap to the LLM monitors, which win OOD because routing is fundamentally
   a *semantic* judgment about question difficulty that an LLM can reason about directly.

See [`writeup/method_comparison_report.md`](writeup/method_comparison_report.md) for the full
results and [`writeup/critique_methodology.md`](writeup/critique_methodology.md) for the
self-critique (what would change the conclusion, where the eval is weakest).

## Repo contents

```
step14_method_comparison.py   # the comparison harness (all 7 methods, ID + OOD eval)
sae_explorer.py               # interactive inspection of which SAE features fire
lib/                          # shared utilities: probes, activations, models, metrics, stimuli
writeup/                      # the report + methodology critique + circuit notes
figures/                      # cosine-overlap and difficulty-gradient result figures
```

`lib/probes.py` holds the linear / attention / SAE probe implementations; `lib/metrics.py` has the
g-mean² and AUC scoring; `lib/tools.py` defines the routing task and the OOD domain shift.

## Where this sits in the larger story

This is one of five linked repos. The same "linear is the play" conclusion shows up in:

- **[cc++-linear-safety-probe]** — a linear probe on frozen Gemma activations beats ShieldGemma 27B
  on public safety benchmarks.
- **[sae-safety-probe]** — an SAE-feature safety classifier that *matches* but never beats the
  linear approach.
- **[hallucination-is-not-lying]** — linear probes cleanly separate hallucination from lying across
  three model families.
- **[model-knows-when-wrong]** — a linear failure-detection probe that powers cheap selective
  prediction.

## Caveats

- Single base model (Llama-3.2-1B) and a single OOD shift (calculator → other tool domains).
- The LLM-monitor numbers depend on the prompt; few-shot examples were hand-picked.
- ID metrics saturate at 1.0 for every white-box method, so the table is really about the OOD
  columns. Don't read the ID columns as separating the methods.

## License

MIT — see [LICENSE](LICENSE). Original research by Nathan Simon.
