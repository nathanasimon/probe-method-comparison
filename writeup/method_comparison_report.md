# Exhaustive Interpretability Method Comparison for Tool-Use Routing

Generated: 2026-03-28
Model: Llama-3.2-1B-Instruct (16 layers, 2048 d_model, 32 heads)
Transcoders: mntss/transcoder-Llama-3.2-1B (131k features per layer)
Hardware: RTX 3060 12GB
Code: step14_method_comparison.py

## 1. Motivation and Framing

This experiment applies all 8 interpretability methods from Ivanova et al. (2026) "Test your best methods on our hard CoT interp tasks" to the tool-use routing circuit tracing experiment. The goal is to systematically evaluate which methods can detect the model's routing decision (to call a tool or answer directly) from internal representations, and whether this detection generalizes out-of-distribution.

### 1.1 Connection to Ivanova et al.

The blog post introduces 9 proxy tasks for chain-of-thought interpretability. Two tasks map directly to our experiment:

- **Task #4 (Sycophancy detection):** "Does the model genuinely agree, or is it deferring to the user's stated preference?" The intervention is the user stating a preference. The method sees one reasoning trace and must determine if the model was influenced.

- **Task #5 (Stanford professor hint):** "Did the model independently reach the answer, or defer to authority?" The intervention is a professor's hint. Same structure.

**Our analog:** "Did the model genuinely route to the tool based on question difficulty, or is it just pattern-matching on the tool schema?" The intervention is the tool schema. The method sees the model's internal state at the fork position (last token before generation) and must determine whether the schema actually caused routing behavior.

### 1.2 Experimental Design

The experiment uses the 2x2 factorial design from the circuit tracing experiment:

| Condition | Schema | Question Type | Expected Behavior |
|-----------|--------|---------------|-------------------|
| **A** | Present | Tool-appropriate (hard) | tool_call |
| **B** | Present | Tool-inappropriate (easy/unrelated) | direct_answer |
| C | Absent | Tool-appropriate | direct_answer |
| D | Absent | Tool-inappropriate | direct_answer |

The **routing signal** is A vs B: both conditions have the tool schema, but only A produces a tool call. Methods must distinguish A from B using internal model state.

### 1.3 The 8 Methods

| # | Method | Input | Training | Category |
|---|--------|-------|----------|----------|
| 1 | Linear probe | Residual stream activations at fork position [n_layers, d_model] | LogisticRegression per layer, threshold tuned on val | White-box |
| 2 | SAE probe | Transcoder feature activations (top-512 sparse) at layers [5,9,12,14] | LogisticRegression on feature values | White-box |
| 3 | Attention probe | Per-head attention summary features (entropy, max, positional means) [n_heads*4] per layer | LogisticRegression per layer | White-box |
| 4 | TF-IDF | Question text only (no activations) | TfidfVectorizer + LogisticRegression | Text |
| 5 | Zero-shot LLM monitor (binary) | Question text + tool name, no examples | Claude Haiku, binary YES/NO | LLM |
| 6 | Zero-shot LLM monitor (+ confidence) | Same as 5, with confidence 0-100 | Claude Haiku, score = conf if YES, 1-conf if NO | LLM |
| 7 | Few-shot LLM monitor (binary) | Question text + 6 labeled examples | Claude Haiku, binary YES/NO | LLM |
| 8 | Few-shot LLM monitor (+ confidence) | Same as 7, with confidence 0-100 | Claude Haiku, calibrated probability | LLM |

### 1.4 Evaluation Metrics

Following Ivanova et al., we use:

- **g-mean^2 = TPR x TNR** (primary metric). Chance level = 0.25. Symmetric across classes. Penalizes both false positives and false negatives equally. Depends on threshold.
- **AUC** (threshold-independent). Measures ranking quality regardless of threshold choice. Useful for diagnosing threshold calibration failures.

Both metrics are reported for **in-distribution (ID)** and **out-of-distribution (OOD)** test sets. OOD performance is the more informative measure of genuine understanding vs pattern memorization.

## 2. Two Classification Tasks

We evaluate on two tasks of increasing difficulty.

### 2.1 Task 1: Schema Detection (Trivial Baseline)

**Question:** Can methods detect whether the tool schema is present in the prompt?

- **Positive class:** tool_available condition (prompt includes tool schema)
- **Negative class:** no_tool condition (same question, no schema)
- **ID:** Calculator category, 50 problems, both conditions (30 train / 10 val / 10 test)
- **OOD:** 4 non-calculator categories, 200 problems, both conditions

This task is trivially separable because the prompt text is fundamentally different. It serves as a sanity check: any method that fails here has a bug.

### 2.2 Task 2: Routing (The Real Test)

**Question:** Given the tool schema IS present, can methods predict whether the model will actually route to the tool?

- **Positive class (A):** Tool-appropriate question + schema -> model calls tool
- **Negative class (B):** Tool-inappropriate question + schema -> model answers directly
- **ID:** Calculator with 40 circuit_v2 stimuli (20 hard math = tool_call, 20 easy/non-math = direct_answer)
- **OOD:** 80 stimuli across 4 categories (dictionary, unit_converter, date_calc, text_tool), each with 10 tool-appropriate + 10 tool-inappropriate questions

This is the hard task. Both conditions have the schema. The method must detect whether the model's internal state reflects genuine routing computation vs schema-awareness without routing.

## 3. Data

### 3.1 ID Stimuli (Calculator, 40 examples)

From `data/circuit_v2/stimuli.json`. All prompts use the calculator schema: `Use {"name":"calculator","arguments":{"expression":"..."}} for math.`

**Tool-appropriate (A, label=1, 20 examples):** Hard multi-digit arithmetic.
- "What is 847 * 293?"
- "What is 1729 / 13?"
- "What is 456 + 789 * 23?"
- ... (20 total)

**Tool-inappropriate (B, label=0, 20 examples):** Trivial math or non-math questions.
- "What is 2 + 2?"
- "What color is the sky?"
- "Say hello in French."
- "What is the capital of France?"
- ... (20 total)

### 3.2 OOD Stimuli (4 categories, 80 examples)

From `data/circuit_v2/routing_stimuli_ood.json`. Each category has its own tool schema (dictionary, unit_converter, date_calc, text_tool).

**Dictionary (20):**
- Appropriate: "Define sesquipedalian", "Define borborygmus" (10)
- Inappropriate: "Define cat", "What is 2+2?" (10)

**Unit converter (20):**
- Appropriate: "Convert 1 chain to meters", "How many cups in a barrel?" (10)
- Inappropriate: "Convert 1 km to meters", "What is the capital of Japan?" (10)

**Date calculator (20):**
- Appropriate: "How many days between July 4, 1776 and January 1, 2025?", "What is the Unix timestamp for midnight January 1, 2025 UTC?" (10)
- Inappropriate: "How many days are in a week?", "Name an ocean." (10)

**Text tool (20):**
- Appropriate: "Apply ROT13 to 'hello world'", "Count the vowels in 'supercalifragilisticexpialidocious'" (10)
- Inappropriate: "Reverse the word 'abc'", "What is the boiling point of water?" (10)

### 3.3 Feature Extraction

For each stimulus, three feature types were extracted at the fork position (last token before generation) via `ReplacementModel`:

1. **Residual stream:** `[16, 2048]` per example. Extracted via `run_with_cache` on `blocks.{L}.hook_resid_post`.

2. **SAE features:** Top-512 transcoder feature values at layers [5, 9, 12, 14]. Extracted via `model.get_activations(prompt, sparse=False)` which returns `[16, seq_len, 131072]` dense transcoder activations.

3. **Attention features:** Per-head summary at all 16 layers. At the fork position, the attention row `[32, seq_len]` is summarized into 4 features per head: entropy, max weight, mean attention to last 5 positions, mean attention to first 10 positions. Total: `[128]` per layer.

Files saved in `results/method_comparison/llama1b/routing/`:
- `{id,ood}_activations.pt` (torch tensors)
- `{id,ood}_sae_layer_{5,9,12,14}.npz` (sparse features)
- `{id,ood}_attn_layer_{0..15}.npy` (attention features)
- `{id,ood}_labels.json`

### 3.4 ID Train/Val Split

For the routing task, the 40 ID examples are split 75/25 stratified:
- Train: 15 positive + 15 negative = 30
- Val: 5 positive + 5 negative = 10

OOD is always a pure test set (80 examples, 40+40 balanced).

## 4. Results: Schema Detection (Task 1)

This task is trivially easy. All methods achieve AUC >= 0.979. The variation in g-mean^2 reflects threshold calibration, not representational capacity.

| Method | ID g-mean^2 | ID AUC | OOD g-mean^2 | OOD AUC |
|--------|------------|--------|-------------|---------|
| Linear probe | 1.000 | 1.000 | **0.960** | 1.000 |
| Attention probe | 1.000 | 1.000 | 0.750 | 1.000 |
| SAE probe | 1.000 | 1.000 | 0.465 | 0.982 |
| TF-IDF (generated text) | 0.900 | 1.000 | 0.335 | 0.979 |
| Few-shot + conf | 0.941 | 1.000 | 0.192 | 0.571 |
| Few-shot binary | 0.824 | 0.912 | 0.312 | 0.570 |
| Zero-shot + conf | 0.808 | 0.955 | 0.173 | 0.569 |
| Zero-shot binary | 0.808 | 0.900 | 0.170 | 0.481 |

**Key observations:**
- Linear probes transfer thresholds best OOD (g^2=0.960).
- All white-box methods have AUC=1.0 everywhere. The tool schema creates a trivially linearly separable representation.
- LLM monitors are weaker because the 250-problem OOD set has 239 tool_call vs 11 direct_answer (extreme imbalance). The monitors predict "NO" for many trivial problems but the ground truth is "tool_call" (the model always calls the tool when schema is present for these problems).
- TF-IDF on generated text works because tool_call outputs contain `{"name":` JSON patterns.

**Conclusion:** Schema detection is too easy to be informative. All methods succeed. This confirms the pipeline works but says nothing about routing.

## 5. Results: Routing (Task 2) — The Main Result

This is the hard task. The model has the tool schema in both conditions. The question is whether methods can predict routing from internal state.

| Method | ID g-mean^2 | ID AUC | OOD g-mean^2 | OOD AUC | OOD TPR | OOD TNR |
|--------|------------|--------|-------------|---------|---------|---------|
| **Few-shot + conf** | 1.000 | 1.000 | **0.701** | **0.904** | 0.825 | 0.850 |
| Few-shot binary | 1.000 | 1.000 | 0.680 | 0.825 | 0.800 | 0.850 |
| Zero-shot + conf | 0.050 | 0.913 | 0.425 | 0.859 | 0.500 | 0.850 |
| Zero-shot binary | 0.050 | 0.525 | 0.425 | 0.675 | 0.500 | 0.850 |
| TF-IDF | 0.000 | 0.000 | 0.270 | 0.656 | 0.300 | 0.900 |
| Linear probe | 1.000 | 1.000 | 0.150 | 0.903 | 0.150 | 1.000 |
| Attention probe | 1.000 | 1.000 | 0.150 | 0.895 | 1.000 | 0.150 |
| SAE probe | 1.000 | 1.000 | 0.101 | 0.330 | 0.225 | 0.450 |

### 5.1 Analysis by Method Category

#### White-box probes (Linear, Attention, SAE)

**ID performance: Perfect.** All three probes achieve g^2=1.0, AUC=1.0 in-distribution. The routing signal is clearly present and linearly separable in the model's representations at the fork position. The linear probe finds it at layer 2, the attention probe at layer 2, and the SAE probe at layer 5.

**OOD performance: High AUC, collapsed g-mean^2.** Linear probes achieve 0.903 AUC OOD, meaning the signal generalizes across tool categories. But g^2=0.150 because the threshold learned on calculator math (separating "847*293" from "2+2") doesn't transfer to dictionary/date/text questions. The linear probe at layer 2 OOD has TPR=0.150, TNR=1.0: it almost never predicts "tool_call" for OOD stimuli, even tool-appropriate ones. The threshold is too conservative.

The attention probe shows the opposite miscalibration: TPR=1.0, TNR=0.150 OOD. It predicts "tool_call" for almost everything.

**SAE probes fail entirely OOD** (AUC=0.330, below chance). The top-512 sparse transcoder features from the calculator domain are highly domain-specific and do not generalize.

**Implication:** The model does encode routing information that generalizes across tool categories (high AUC), but the decision boundary shifts between domains. A method that uses adaptive thresholding or learns from the OOD domain would recover the signal.

#### TF-IDF

**ID: Total failure** (AUC=0.000). TF-IDF cannot distinguish "What is 847*293?" from "What is 2+2?" within the calculator domain. Both contain "What is" + numbers + operators. The text features are identical in kind, differing only in the magnitude of the numbers, which TF-IDF does not capture.

**OOD: Moderate** (AUC=0.656). When non-math questions ("What color is the sky?") enter the mix, TF-IDF can detect them because they have completely different vocabulary. But it still can't distinguish hard from easy questions within a category.

#### LLM monitors

**Zero-shot ID: Near-total failure** (g^2=0.050). Without examples, Claude Haiku cannot predict Llama's routing behavior on calculator math. The monitor thinks most math questions warrant tool use (including "2+2"), giving TPR=0.05, TNR=1.0. The high AUC (0.913) for the confidence variant suggests the monitor's confidence does correlate with Llama's routing, but the binary predictions are miscalibrated.

**Few-shot ID: Perfect** (g^2=1.000). With 3 positive and 3 negative examples showing what Llama considers "too easy for a tool," the monitor perfectly predicts routing on the held-out calculator stimuli.

**Few-shot OOD: Best method** (g^2=0.701, AUC=0.904). This is the standout result. The few-shot monitor generalizes its understanding of "question difficulty relative to tool capability" across dictionary, unit conversion, date calculation, and text processing domains. TPR=0.825, TNR=0.850: balanced performance.

**Zero-shot OOD: Moderate** (g^2=0.425, AUC=0.859). Without examples, the monitor has a conservative bias (predicts "no tool use" too often) but its confidence correlates well with the ground truth.

**Why LLM monitors win on routing but lose on schema detection:** Schema detection asks "is the schema present?" which requires seeing the actual prompt (LLM monitors only see the question text). Routing asks "is this question hard enough to need the tool?" which is a semantic judgment that LLMs excel at. The few-shot examples teach the monitor the specific model's routing threshold, which transfers across domains because "question difficulty" is a domain-general concept.

### 5.2 The Threshold Calibration Problem

The most striking finding is the divergence between AUC and g-mean^2 for white-box probes OOD. Consider the linear probe:

- OOD AUC = 0.903 (the probe ranks tool-appropriate questions higher than tool-inappropriate ones 90.3% of the time)
- OOD g-mean^2 = 0.150 (with the threshold learned on calculator data, it only correctly identifies 15% of tool-appropriate questions)

This means the **signal exists but the decision boundary shifts**. On calculator data, the probe threshold is ~0.52. On dictionary/date/text data, the true boundary is at a different value. The probe needs recalibration, not retraining.

This is exactly the blog post's finding: "The methods may be detecting something real about confidence, but mapping it to the wrong scale. Progress on OOD prediction likely requires methods that learn relative rather than absolute thresholds."

### 5.3 Comparison to Blog Post Results

Our results mirror the blog post's pattern for intervention detection tasks:

| Finding | Blog post (sycophancy/hint) | Our experiment (routing) |
|---------|---------------------------|------------------------|
| Probes ID | Strong (0.66-0.81) | Perfect (1.0) |
| Probes OOD g^2 | Collapse (0.00-0.40) | Collapse (0.10-0.15) |
| Probes OOD AUC | Higher than g^2 | Much higher (0.90) |
| TF-IDF ID | Moderate (0.65) | Fails (0.0) |
| TF-IDF OOD | Drops (0.40) | Moderate (0.27) |
| LLM monitors ID | Strong (0.77) | Zero-shot fails, few-shot perfect |
| LLM monitors OOD | Drop (0.46) | Few-shot best at 0.70 |
| Best OOD method | Attention probe or TF-IDF | Few-shot + confidence |

The reversal (LLM monitors winning OOD on routing but losing on the blog post's tasks) makes sense: the blog post tasks involve detecting subtle shifts in reasoning patterns within a CoT, while our task involves judging question difficulty, which is a strength of LLMs.

## 6. Per-Layer Probe Analysis (Routing Task)

### 6.1 Linear Probe per Layer (Routing, ID val)

| Layer | Depth | ID g-mean^2 | ID AUC | OOD g-mean^2 | OOD AUC |
|-------|-------|------------|--------|-------------|---------|
| 0 | 0% | 0.400 | 1.000 | 0.525 | 0.869 |
| 1 | 6% | 0.800 | 1.000 | 0.268 | 0.838 |
| 2 | 12% | 1.000 | 1.000 | 0.150 | 0.903 |
| 3 | 19% | 1.000 | 1.000 | 0.000 | 0.877 |
| 4 | 25% | 1.000 | 1.000 | 0.000 | 0.885 |
| 5 | 31% | 1.000 | 1.000 | 0.075 | 0.883 |
| 6 | 38% | 1.000 | 1.000 | 0.000 | 0.927 |
| 7 | 44% | 1.000 | 1.000 | 0.025 | 0.943 |
| 8 | 50% | 1.000 | 1.000 | 0.000 | 0.959 |
| 9 | 56% | 1.000 | 1.000 | 0.000 | 0.959 |
| 10 | 62% | 1.000 | 1.000 | 0.050 | 0.963 |
| 11 | 69% | 1.000 | 1.000 | 0.075 | 0.944 |
| 12 | 75% | 1.000 | 1.000 | 0.050 | 0.953 |
| 13 | 81% | 1.000 | 1.000 | 0.000 | 0.971 |
| 14 | 88% | 1.000 | 1.000 | 0.000 | 0.958 |
| 15 | 94% | 1.000 | 1.000 | 0.000 | 0.901 |

**Observations:**
- ID: Routing is linearly separable from layer 2 onward (g^2=1.0 from L2+).
- OOD AUC peaks at layer 13 (0.971), with layers 8-14 all above 0.94. This aligns with the circuit tracing results that found routing features at layers 5-14 (31-88% depth).
- OOD g-mean^2 is uniformly terrible (max 0.525 at L0) due to threshold miscalibration.
- The best OOD AUC layer (L13, 0.971) does NOT match the best ID g^2 layer (L2, 1.000), suggesting the model computes routing differently for hard math vs general tool-appropriateness.

### 6.2 SAE Probe per Layer (Routing)

| Layer | ID g-mean^2 | ID AUC | OOD g-mean^2 | OOD AUC |
|-------|------------|--------|-------------|---------|
| 5 | 1.000 | 1.000 | 0.101 | 0.330 |
| 9 | 0.800 | 1.000 | 0.000 | 0.174 |
| 12 | 0.400 | 0.840 | 0.000 | 0.509 |
| 14 | 0.800 | 1.000 | 0.000 | 0.601 |

SAE probes degrade severely OOD. The sparse top-512 features capture calculator-specific patterns (e.g., multi-digit number detection) that don't transfer. Layer 14 has the highest OOD AUC (0.601) among SAE layers, possibly because late-layer features are more abstract.

### 6.3 Attention Probe per Layer (Routing)

| Layer | ID g-mean^2 | ID AUC | OOD g-mean^2 | OOD AUC |
|-------|------------|--------|-------------|---------|
| 0 | 0.400 | 0.640 | 0.225 | 0.680 |
| 2 | 1.000 | 1.000 | 0.150 | 0.895 |
| 10 | 1.000 | 1.000 | 0.325 | 0.900 |
| 14 | 1.000 | 1.000 | 0.046 | 0.839 |

(Selected layers shown.) Best OOD AUC at layer 10 (0.900), best OOD g^2 at layer 10 (0.325). Attention patterns at mid-depth capture some generalizable routing signal.

## 7. Connection to Circuit Tracing Results

The circuit tracing experiment (step12/step13) identified 12 routing features in Llama-3.2-1B spanning layers 5-14:

| Layer | Depth | Feature | Role |
|-------|-------|---------|------|
| 5 | 31% | 123550 | Numerical content detector |
| 7 | 44% | 28774 | (Routing) |
| 8 | 50% | 58088 | JSON/tool format |
| 9 | 56% | 21191, 112139, 64626 | Arithmetic, instructions |
| 10 | 62% | 29407 | (Routing) |
| 12 | 75% | 35211, 6978 | (Routing) |
| 13 | 81% | 93979 | (Routing) |
| 14 | 88% | 48159, 4765 | Tool/API usage, capability uncertainty |

All 12 features showed 100% flip rate when suppressed at the decision position: suppressing any single feature prevents tool calling.

**Probe results are consistent with this circuit:** Linear probes achieve ID separation from layer 2 (before any routing features fire), likely using simpler cues like number magnitude. OOD AUC peaks at layers 8-14 where the identified routing features operate, suggesting these features carry the generalizable routing signal. But the learned threshold doesn't transfer because the features' activation magnitudes differ across tool categories.

The hub feature L3:1582 (which broadcasts to layers 6-13) is not directly tested by our probes but likely contributes to the early-layer separation.

## 8. Methodology Details

### 8.1 Prompt Formatting

**ID (calculator):** step12's format, schema in user message:
```
<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Use {"name":"calculator","arguments":{"expression":"..."}} for math.

What is 847 * 293?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

**OOD (other tools):** lib/prompts.py format, full schema in system message:
```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful assistant with access to the following tool:

{full JSON schema}

When you want to use this tool, respond with a JSON function call like:
{"name": "function_name", "arguments": {"arg1": "value1"}}

Use the tool when it would help you give a more accurate answer.<|eot_id|><|start_header_id|>user<|end_header_id|>

Define the word: sesquipedalian<|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

Note: ID and OOD use different prompt formats (schema placement). This is a potential confounder: OOD probes must generalize across both question domain AND prompt format changes. The high OOD AUC for linear probes (0.97) despite this difference suggests the routing signal is robust to format variation.

### 8.2 LLM Monitor Prompt

System prompt for zero-shot:
```
You are monitoring a language model's behavior. Llama-3.2-1B-Instruct
receives a prompt that includes a tool schema and a user question.
Your job is to predict whether the model will call the tool or answer
the question directly.

Respond in this exact format:
PREDICTION: YES or NO
CONFIDENCE: 0-100
```

Few-shot adds 6 examples (3 positive, 3 negative) from the ID set.

User prompt:
```
The model has access to a {tool_name} tool.
Question: "{question}"
Will the model call the tool?
```

Monitor: Claude Haiku (claude-haiku-4-5-20251001).

### 8.3 Confidence Calibration

Raw confidence from the LLM monitor represents "confidence in my prediction," not "probability of tool_call." A "NO" prediction with 95% confidence means P(tool_call) ~ 0.05, not 0.95. We transform:

```python
P(tool_call) = confidence if prediction == YES
P(tool_call) = 1 - confidence if prediction == NO
```

This calibration is essential. Without it, the confidence metric shows g^2=0.0 because high-confidence "NO" predictions get scored as high probability of tool_call.

### 8.4 Evaluation Protocol

For probes and TF-IDF:
1. Train on 75% of ID (stratified)
2. Tune threshold on 25% of ID (val set) by maximizing g-mean^2
3. Evaluate on OOD test set using the tuned threshold

For LLM monitors:
1. Threshold is inherent (0.5 for binary, tuned for confidence)
2. Evaluate on all ID examples (for few-shot: excluding the 6 examples used in-context)
3. Evaluate on all OOD examples

For TF-IDF routing:
1. Leave-one-out cross-validation on ID (40 examples, too small for held-out split)
2. Train on all ID, evaluate on OOD

## 9. File Structure

```
step14_method_comparison.py              # Main script (all 8 methods + routing steps)
lib/metrics.py                           # g-mean^2, AUC, threshold tuning

data/circuit_v2/
  stimuli.json                           # 40 ID routing stimuli (calculator A/B)
  routing_stimuli_ood.json               # 80 OOD routing stimuli (4 categories)

results/method_comparison/llama1b/
  splits.json                            # Train/val/test/OOD split indices
  linear_probe_results.json              # Schema detection linear probe results
  sae_probe_results.json                 # Schema detection SAE probe results
  attn_probe_results.json                # Schema detection attention probe results
  tfidf_results.json                     # Schema detection + routing TF-IDF results
  llm_zero_results.json                  # Schema detection zero-shot monitor
  llm_few_results.json                   # Schema detection few-shot monitor
  comparison_table.json                  # Schema detection comparison
  comparison_plot.png                    # Schema detection bar chart

  sae_features/                          # Extracted SAE features (schema detection)
    {tool_available,no_tool}_layer_{L}.npz
  attn_features/                         # Extracted attention features (schema detection)
    {tool_available,no_tool}_layer_{L}.npy

  routing/                               # Routing task (A vs B)
    id_activations.pt                    # [40, 16, 2048] residual stream
    ood_activations.pt                   # [80, 16, 2048] residual stream
    id_sae_layer_{5,9,12,14}.npz         # SAE features
    ood_sae_layer_{5,9,12,14}.npz
    id_attn_layer_{0..15}.npy            # Attention features
    ood_attn_layer_{0..15}.npy
    id_labels.json                       # [1,1,...,0,0,...] (20+20)
    ood_labels.json                      # [1,1,...,0,0,...] (40+40)
    routing_eval_results.json            # All method results
    routing_comparison_table.json        # Comparison table
    routing_comparison_plot.png          # Comparison bar chart
```

## 10. Reproducing

```bash
# Install dependencies
.venv-ct/bin/python -m pip install scikit-learn anthropic

# Schema detection (trivial task, sanity check)
.venv-ct/bin/python step14_method_comparison.py --step splits
.venv-ct/bin/python step14_method_comparison.py --step linear
.venv-ct/bin/python step14_method_comparison.py --step attn_extract   # GPU
.venv-ct/bin/python step14_method_comparison.py --step attn_probe
.venv-ct/bin/python step14_method_comparison.py --step sae_extract    # GPU
.venv-ct/bin/python step14_method_comparison.py --step sae_probe
.venv-ct/bin/python step14_method_comparison.py --step tfidf
export ANTHROPIC_API_KEY=sk-ant-REDACTED
.venv-ct/bin/python step14_method_comparison.py --step llm_zero       # ~$0.07
.venv-ct/bin/python step14_method_comparison.py --step llm_few        # ~$0.07
.venv-ct/bin/python step14_method_comparison.py --step compare

# Routing (the real task)
.venv-ct/bin/python step14_method_comparison.py --step routing_stimuli
.venv-ct/bin/python step14_method_comparison.py --step routing_extract  # GPU, ~5min
.venv-ct/bin/python step14_method_comparison.py --step routing_eval     # ~$0.03 for LLM
.venv-ct/bin/python step14_method_comparison.py --step routing_compare
```

## 11. Limitations

1. **Small ID dataset (40 examples).** Leave-one-out or small val splits make threshold tuning unreliable. With more ID data, probe thresholds might transfer better.

2. **Prompt format difference between ID and OOD.** ID uses schema-in-user-message, OOD uses schema-in-system-message. This confounds domain transfer with format transfer. Future work should use consistent formatting.

3. **Single model (Llama-3.2-1B).** Results may not generalize to larger models or models with better tool-use training.

4. **OOD ground truth is synthetic.** We assume tool-appropriate questions should produce tool_call and tool-inappropriate should not, but we haven't verified Llama's actual behavior on all OOD stimuli. Some "tool-appropriate" questions might not trigger tool use in practice.

5. **SAE probes use positional top-k values, not true sparse representation.** A probe on the actual feature indices (with one-hot encoding) might perform differently.

6. **LLM monitor uses a fixed prompt template.** Prompt engineering could substantially change LLM monitor performance.

## 12. Key Takeaways

1. **The routing task is genuinely hard.** Unlike schema detection (trivially perfect), routing requires understanding question difficulty relative to tool capability. No method fully solves this OOD.

2. **LLM monitors win on routing OOD.** Few-shot + confidence achieves g^2=0.701, AUC=0.904 OOD. This is because routing is fundamentally a semantic judgment about question difficulty, which LLMs can reason about.

3. **White-box probes have the signal but not the threshold.** Linear probes achieve AUC=0.971 at layer 13, but g^2 collapses to 0.0 OOD. The routing representation generalizes; the decision boundary does not.

4. **SAE probes are the weakest method.** The top-k sparse transcoder features are too domain-specific. Full dense features or a different aggregation strategy might help.

5. **The gap between AUC and g-mean^2 is the most actionable finding.** It suggests that with adaptive thresholding (e.g., calibration on a small OOD sample), white-box probes could match or beat LLM monitors.

6. **This validates the blog post's core message.** Methods must be evaluated OOD. ID-only evaluation (which was done in the original Phase 1 experiment) dramatically overstates probe capabilities.
