# Circuit Tracing for Tool-Use Routing: What Went Wrong and How to Do It Right

---

## PART 1: EVERYTHING WRONG WITH THE CURRENT PAPER

### 1. Methodological Level: You Did Probing, Not Circuit Tracing

This is the core problem. The paper claims to "locate circuits" but uses cosine similarity between residual stream activations across conditions. That is **activation analysis**, not circuit tracing.

**What you did:**
```
residual_stream[tool_present] vs residual_stream[tool_absent]
→ cosine similarity per layer
→ find layer with min cosine = "routing layer"
```

**What circuit tracing actually is:**
```
build replacement model with interpretable features (CLT/SAE)
→ identify which specific features activate
→ trace which features causally influence which other features
→ identify the computational path from input to output token
→ validate with perturbation experiments on individual features
```

Cosine similarity tells you *where* activations diverge. It says nothing about *what computation is happening*. You have found a shadow on the wall and named it a mechanism.

---

### 2. The "Routing Layer" Concept Is Not Well-Defined

You define the routing layer as the layer with minimum cosine similarity between conditions. This is problematic for several reasons:

**2a. Minimum cosine ≠ causal locus.** The layer where representations diverge most could be *downstream* of where the actual routing decision is made. If layer 15 reads from layer 10 and amplifies a routing signal, you'd see the divergence at 15 but the mechanism is at 10.

**2b. The metric conflates magnitude and direction.** Cosine similarity is direction-only. A small routing signal that grows consistently across many layers would be missed; a large spurious divergence from positional encoding would be flagged. You need both direction and magnitude (i.e., the actual norm of the difference vector).

**2c. GPT2-XL exposes this directly.** Min cosine = 0.709 at layer 0. Layer 0 is post-embedding, pre-attention. There is no computation there. This is a tokenization/positional artifact from the tool schema tokens being embedded differently than the no-schema tokens. The fact that your method flags this as the "routing layer" for GPT2-XL shows the metric is measuring something other than routing. This result should have triggered a methodological alarm, not been reported as a finding.

**2d. Pythia2.8B is the same problem in reverse.** Min cosine at the last layer means the residual stream barely diverges until the model is forced to generate an output token. This likely means Pythia is not doing any meaningful tool-schema processing — the divergence is a generation artifact. These two models should have been excluded or treated as controls/negative results.

---

### 3. Linear Probes Are Not Evidence of a Circuit

Section 2.2 reports probe accuracy and treats high accuracy as evidence that "tool-use routing is linearly represented." This is true but almost trivially so and does not advance your claim.

**What high probe accuracy means:** The information distinguishing "tool present" from "tool absent" conditions is accessible in a linear read of the residual stream at that layer. This was essentially guaranteed by your experimental design — you've given the model a completely different system prompt, so of course the residual stream encodes this difference somewhere.

**What it doesn't mean:**
- It does not identify which features carry the signal
- It does not show whether the probe direction causally controls tool-call behavior or is a correlate
- It does not distinguish between the model "routing" tool use vs. simply encoding context

Anthropic's framework would never stop at probe accuracy. They use probes as *starting points* to identify candidate directions, then validate causality through feature-level perturbations and check whether downstream features change as predicted. You only do the first step.

---

### 4. The Causal Validation Is Too Weak for Your Claims

Section 2.5 reports activation steering results:
- force_tool_use: 29/100 flipped
- suppress_tool_use: 40/100 flipped

These flip rates are **29–40%**. That means your "causal validation" fails 60–71% of the time. You report this without comment.

**Problems:**

**4a. What causes the non-flips?** This is the most interesting question and you ignore it entirely. If you've found the routing circuit, why doesn't it work most of the time? Possible explanations:
- The steering direction is correct but the magnitude needs calibration per example
- The routing direction is one of multiple contributing factors and other factors dominate
- The probe direction is a correlate, not the causal direction (common in residual stream steering)
- Your direction is correct but you're steering at the wrong layer (you steer at the routing layer, but the direction may need to be planted earlier to propagate)

**4b. No comparison to baseline.** What % flip if you steer in a random direction of the same norm? If random directions also flip ~20–30%, your result is not impressive.

**4c. Only tested on one model (qwen1.5b).** Why? This is the section that most needs replication across models.

**4d. "Flipped" is underspecified.** Does "flipped" mean the model went from generating no tool call to generating a tool call? Or did it just change some output? This needs a precise operational definition.

---

### 5. The Universality Result (phi3mini) Is Overclaimed

"UNIVERSAL routing circuit (mean cosine = 0.969)" reported for phi3mini.

**What this actually shows:** The routing direction extracted from one task category has high cosine similarity with directions extracted from other task categories — within phi3mini.

**What you'd need to claim universality:**
- That the *same features* (in SAE/CLT terms) are active across tasks, not just that directions are similar
- That the same features *causally drive* routing across tasks, shown through task-specific perturbation
- Ideally, replication on at least one other model

Similar directions in residual stream space can come from completely different underlying features (the superposition problem). Two probes pointing in similar directions could represent two totally different computations that happen to share a projection. The paper treats geometric similarity as mechanistic identity. That's the central error of pre-mechanistic interpretability work.

---

### 6. The Difficulty Modulation Section Is Unpublishable As-Is

Section 2.4 consists of: a figure title, a figure reference, and no statistics.

You claim "the routing circuit is connected to self-knowledge of capability." This would be a genuinely important finding — it's the "when to call a tool" question that the field hasn't answered. But you have:
- No correlation coefficients
- No significance tests
- No description of how "difficulty" was operationalized
- No description of what the gradient actually shows
- No replication across models

If this finding is real, it's the most important part of your paper and it needs to be the centerpiece, not a placeholder.

---

### 7. Cross-Model Comparisons Are Confounded

You compare routing layer locations across six models:
- qwen1.5b: layer 27
- llama1b: layer 11
- gemma1b: layer 25
- gpt2xl: layer 24
- pythia2.8b: layer 31
- phi3mini: layer 19

**Problems with this comparison:**

**7a. These models have different total depths.** Llama-1B has ~16 layers; Qwen-1.5B has ~28 layers. Reporting absolute layer numbers is meaningless without normalizing to relative depth (layer/total_layers). Layer 11 in a 16-layer model is ~69% depth; layer 27 in a 28-layer model is ~96% depth. These are very different positions.

**7b. Some models aren't instruction-tuned for tool use.** GPT2-XL and Pythia2.8B were not trained on tool-use data. Your matched-pair design assumes the model "routes" tool calls, but these models may have no routing circuit to find — they just respond to tokenized differences in the prompt. Including them contaminates your comparison.

**7c. The models weren't selected with any hypothesis in mind.** What is the scientific question being asked by comparing these six models? "Better tool-use capability" is mentioned but never operationalized or measured.

---

### 8. The Matched-Pair Design Has a Hidden Confounder

Your design: same user message, tool schema present vs. absent in system prompt.

**The confounder:** When the tool schema is absent, the model cannot call a tool even if it wants to. So differences in the residual stream could reflect:

(a) The model actively routing to "use tool" vs "answer directly" — which is what you want to measure

(b) The model simply encoding "a tool schema is in the context" as a contextual feature, without any routing decision

These are very different computations and your design cannot distinguish them. You need conditions where the tool schema is present but the model should *not* call the tool (e.g., questions that are trivially answerable without any tool), and conditions where no schema is present but the answer requires the kind of computation the tool would perform. A 2x2 design (schema present/absent × tool-appropriate question/not) would let you isolate routing from schema-encoding.

---

### 9. The Visualizations Are Beautiful But Non-Inferential

You have 48 brain visualizations across 6 models. None of them are analyzed in the text. They appear to serve as rhetorical devices ("look at all this work") rather than analytical outputs. Either:
- Analyze them and report what they show
- Remove them

A visualization that isn't interpreted in text is not evidence. It's decoration.

---

### 10. Abstract Claims Are Not Matched by Results

Abstract: "we locate the routing layer, extract the routing direction via linear probes, test for confidence modulation via difficulty gradients, and validate causality via activation steering."

Actual results:
- Routing layer: located by a questionable metric, with two clearly artifactual results
- Routing direction: extracted but not interpreted at the feature level
- Confidence modulation: asserted without statistics
- Causality: partially validated at 29–40% flip rate with no baseline comparison

The abstract describes a complete paper. The results section describes a pilot study.

---

---

## PART 2: END-TO-END CIRCUIT TRACING FOR TOOL-USE ROUTING

The following is a complete methodology to do this properly, using Anthropic's framework applied to your problem.

---

### Step 0: Prerequisites and Model Selection

**Use only models with CLT/transcoder support.** As of mid-2025, Anthropic's open-source circuit-tracer supports `gemma-2-2b` (recommended — best tooling via GemmaScope + Neuronpedia) and `llama-3.2-1b` (supported in demo notebooks). Start with `gemma-2-2b`. It has the most community tooling, the most pre-trained transcoders, and the most validation data from the Anthropic team.

**Do not include GPT2-XL or Pythia.** They have no tool-use training and no transcoder support. They are negative controls at best.

**Installation and setup:** See the official circuit-tracer README at `github.com/safety-research/circuit-tracer` for current install instructions — the library is under active development and install steps change. For a no-code starting point before writing any experiment code, use the Neuronpedia hosted interface at `neuronpedia.org/gemma-2-2b/graph` to manually generate and inspect attribution graphs on single prompts. Do this first. It costs nothing and tells you within 10 minutes whether the tooling is producing sensible output on your prompts before you invest in a full pipeline.

---

### Step 0.5: Get the Tool-Call Prompt Right Before Anything Else

This step did not exist in the original guide because it seemed like a minor implementation detail. It is not. The prompt format determines what the model's routing decision actually is, and getting it wrong means you are tracing the wrong computation entirely.

**The core problem:** instruct models have chat templates, and those templates may silently ignore or misformat tool schemas depending on how they are passed in. Gemma-2-2B-IT is a confirmed example: passing a tool schema via the native `tools=` parameter in the chat template produces output identical to no-tool-present — the parameter is silently dropped. The model never sees the schema, so there is no routing decision to trace. You are not getting a false positive; you are getting noise because the experimental manipulation never happened.

**Test this before running any attribution graphs.** For each model, run three prompt variants and check the first-token probability distribution:

1. **Native tools parameter** — pass schema via the chat template's `tools=` argument. If the first token and probability are identical to the no-tool condition, the parameter is being silently ignored. Do not use this format.
2. **Explicit schema in system prompt** — paste the tool schema as text into the system prompt with clear instructions on how to invoke it. Check whether the model actually commits to a tool-call format (high probability on `{`, `<tool_call>`, or similar opening token).
3. **Explicit schema with format constraint** — add explicit instruction ("respond ONLY with JSON, not a code block") if the model defaults to markdown code blocks instead of structured output.

**What "passing" looks like:** the tool-present condition should produce a fundamentally different first token than the tool-absent condition, with high confidence (>80% probability). Gemma at 65% on `{"` with the explicit_fc format is acceptable for initial exploration but introduces an instruction-following confounder — the model may be routing based on "respond only with JSON" rather than "a tool is available." Test whether routing features change when you vary the constraint wording; if they do, you are tracing instruction-following, not tool-routing.

**The layer-0 artifact and prompt design are connected.** When Gemma's top routing features are all layer-0 activations on "use", "for", and `{` — tokens literally present in the schema string — that is a sign the model is doing shallow schema-token detection, not routing computation. This can happen even with a working prompt format. It means your pruning threshold is too loose and surface-level schema-encoding features are dominating over deeper routing features. The fix is to tighten the node attribution threshold (try 0.3–0.5 instead of 0.1) until layer-0 token detectors drop out, and check whether anything meaningful survives at mid-to-late layers. If nothing survives after tightening, the model may genuinely not have a routing circuit — it may be pattern-completing from schema tokens to output format without any intermediate computation. That is itself a publishable finding.

**Llama-specific note:** Llama-3.2-1B-Instruct with an explicit JSON schema in the system prompt produces `{"` at 94.9% confidence vs `To` at 84.9% for the no-tool condition. That is a clean differentiation. The Llama transcoders (mntss, available through the circuit-tracer library) are not yet indexed on Neuronpedia, which means you cannot look up feature labels interactively. Use auto-interpretation instead — see Step 4d.

---

### Step 1: Experimental Design (Fixed)

#### 1a. The 2x2 Design You Actually Need

Rather than your matched-pair, use a factorial design:

| Condition | Tool Schema | Question Type | Expected Behavior |
|-----------|-------------|---------------|-------------------|
| A | Present | Tool-appropriate | Should call tool |
| B | Present | Tool-inappropriate | Should NOT call tool |
| C | Absent | Tool-appropriate | Cannot call tool |
| D | Absent | Tool-inappropriate | No tool, no routing needed |

**Tool-appropriate questions:** Require computation the tool is designed for (e.g., "What is 847 x 293?" for a calculator tool, "What is the capital of Uruguay?" for a search tool)

**Tool-inappropriate questions:** Answerable trivially from parametric knowledge or don't match the tool schema (e.g., "What is 2 + 2?" when a complex calculator tool is present, "Write a haiku" when a search tool is present)

The **routing signal** is A vs B (schema present, behavior varies). The **schema-encoding signal** is A vs C or B vs D. These need to be separated.

#### 1b. Stimulus Construction

For each of your 5 task categories, create 50 easy items (model can answer correctly without tool) and 50 hard items (model makes errors without tool, benefits from tool), with surface form matched exactly across difficulty levels.

Difficulty must be **empirically validated** — run the base model with no tool schema on all items first, score correctness, and use that empirical accuracy as your difficulty measure. Do not pre-assign difficulty by intuition. This operationalizes "difficulty" in a way that supports the difficulty modulation analysis and makes the claim about capability self-knowledge falsifiable.

#### 1c. Stimulus Controls

Within each condition, hold constant the token count of the user message (pad if necessary), the syntactic structure (use templates), and the exact tool schema tokens (identical schema across all tool-present conditions). Any surface difference between conditions that isn't the schema presence/absence is a confounder.

---

### Step 2: Build the Replacement Model

This is the step your paper skips entirely and is the heart of Anthropic's method.

#### 2a. Load Pre-trained Transcoders

For Gemma-2-2B, pre-trained cross-layer transcoders (CLTs) are available from GemmaScope and load through the circuit-tracer library directly. The replacement model substitutes interpretable CLT features for the model's raw MLP neurons. Each CLT feature reads from the residual stream at one layer and writes to all subsequent layers — this cross-layer architecture is what makes the circuits tractable and distinguishes this from SAE-based approaches that treat each layer independently.

Tell Claude Code: load the Gemma-2-2B replacement model using the circuit-tracer library's built-in transcoder loader for GemmaScope. The library handles the download. Target device is CUDA; fall back to CPU for debugging only.

#### 2b. Validate the Replacement Model on Your Task

Before any analysis, check that the replacement model's top-1 token predictions match the original model on your specific stimuli. The Anthropic methods paper reports ~50% exact match as their target — if you're well below that specifically on tool-call formatting tokens (the `<tool_call>` opener, the function name token, the opening brace), flag it. That mismatch is itself an interesting finding: it means the transcoders, trained on base model activations, didn't learn the instruct fine-tuning's tool-call format features. Don't ignore it, don't abort — report it and continue, noting that routing-candidate features found despite low fidelity on format tokens are more conservative estimates.

Tell Claude Code: after building the replacement model, run top-1 token agreement across all four conditions of your 2x2 design. Print agreement rates broken out by condition, and separately for tool-call-format tokens vs. other tokens.

---

### Step 3: Generate Attribution Graphs

This is the core analysis. For each stimulus, you generate a graph showing which features causally contributed to the output token being explained.

#### 3a. Single-Prompt Attribution Graphs

The target token for each tool-present stimulus is the first token of the tool call — typically the opening of `<tool_call>`, `{"`, or the function name token, whichever the model produces first. This is the moment of the routing decision. Do not target a mid-sequence token; you want to explain why the model committed to a tool call at all, not how it formatted the arguments.

**On pruning thresholds:** the right threshold is not fixed — it depends on what survives. Start at node_threshold=0.1 (10% attribution) and inspect the layer distribution of what remains. If the top routing candidates (features present in tool graphs but absent in no-tool graphs) are clustered at layer 0 with labels corresponding to tokens literally present in your schema string ("use", "for", `{`, parameter names), your threshold is too loose. These are schema-encoding artifacts, not routing computation. Tighten to 0.3, then 0.5, until layer-0 token detectors drop out. The goal is to find features at mid-to-late layers that are not simply detecting the presence of specific schema tokens. If nothing survives at 0.5, report that — it means the dominant signal in this model's routing is shallow schema-token detection, not deeper computation.

**Empirically confirmed VRAM budgets:** lazy_encoder=True, lazy_decoder=True is essential for 12GB GPUs — cuts transcoder VRAM from ~8.7GB to ~132MB. offload=None is required (not offload="cpu") — CPU offload causes device mismatches between attribution phases. Use subprocess isolation between models to prevent VRAM leaks. Peak observed: 4.9GB (Llama-3.2-1B), 8.0GB (Gemma-2-2B).

Tell Claude Code: for each stimulus in condition A (tool present, tool-appropriate), generate an attribution graph targeting the first tool-call token. Start with node_threshold=0.1. After generating, check the layer distribution of routing candidates (tool-only features). If more than 50% of top-10 routing candidates are at layer 0, rerun with node_threshold=0.3. Save each graph as JSON with the threshold used recorded in metadata. Also generate graphs for condition B (tool present, tool-inappropriate) targeting each prompt's first output token.

#### 3b. The Critical Comparison: Tool-Call vs Direct-Answer

For the same tool schema in context, compare graphs where the model calls the tool (condition A) against graphs where it answers directly (condition B). The set-difference of nodes — features present in A's graphs but absent from B's — are your routing candidates. Features present in both are shared question-understanding computation and are not the routing circuit.

This comparison is the methodological core. Do not compare tool-present vs tool-absent (your current design) — that compares schema-encoding to no-schema-encoding, not routing-decision to no-routing-decision. The 2x2 design exists precisely to enable this contrast.

Tell Claude Code: for each matched A/B pair (same schema, tool-appropriate vs tool-inappropriate question), compute the node set difference. Aggregate across all pairs to find features that consistently appear in tool-call graphs but not direct-answer graphs. These are your routing feature candidates.

---

### Step 4: Identify and Interpret Routing Features

#### 4a. Automatic Feature Labeling via Neuronpedia

Take your routing candidate feature IDs and look them up on Neuronpedia (`neuronpedia.org/gemma-2-2b`). Neuronpedia hosts pre-computed natural language labels and max-activating dataset examples for Gemma-2-2B features from the GemmaScope project. This is free, requires no code, and is where you will do the most intellectually interesting work in the entire project — reading what features actually represent.

The circuit-tracer library also has a Neuronpedia API wrapper. Tell Claude Code to query feature labels programmatically for your full routing candidate list, so you can sort and filter by label content rather than manually looking up each one.

#### 4b. Manual Feature Activation Analysis

For your top ~20 routing features by attribution weight, Neuronpedia shows the dataset examples (from The Pile and other corpora) that most strongly activate each feature. Read these. This is how you determine whether a feature represents "tool available", "capability uncertainty", "task type recognition", or something structurally different. You are reading the feature's meaning from what it responds to across a broad corpus — not from your task stimuli, which would be circular.

The Anthropic biology paper does this manually for every feature they discuss in a case study. There is no shortcut. Block out time for it.

#### 4d. Auto-Interpretation for Models Without Neuronpedia Coverage

Llama-3.2-1B transcoders (mntss) are not yet indexed on Neuronpedia — individual feature lookups return 404. This does not mean the features are uninterpretable; it means you have to generate the labels yourself.

Auto-interpretation procedure: for each of your top routing candidate features, run the replacement model on a diverse set of ~100 short text inputs spanning different domains and styles. Record the feature's activation value on each input. Sort inputs by activation, descending. Read the top 20 — these are the contexts the feature responds to most strongly. Read the bottom 20 — these are contexts it ignores. A feature that fires strongly on "I'm not sure how to calculate...", "I don't know the exact figure for...", and "This requires looking up..." but weakly on "The answer is simply 2+2..." is a capability-uncertainty feature by that evidence, regardless of whether Neuronpedia has a pre-computed label for it.

This is slower than Neuronpedia but produces the same kind of evidence. Anthropic uses max-activating dataset examples from The Pile for the same purpose — you are doing the same thing on a smaller, targeted corpus.

Tell Claude Code: for the top 15 routing candidate features in the Llama graphs (by attribution weight in the A-minus-B set-difference), run the replacement model on a 100-example diverse corpus covering math word problems, trivia questions, creative writing prompts, and factual recall questions. For each feature, print the top-10 and bottom-5 activating examples with activation values. Save to a readable text file for manual inspection.

After labeling, sort your routing candidates into functional groups. The hypothesis-driven taxonomy to test is:

1. **Schema-detection features** — activate on tool schema tokens in context
2. **Capability-uncertainty features** — activate on questions the model is uncertain about answering from memory
3. **Task-type features** — activate on specific question categories (math, lookup, conversion, etc.)
4. **Format-routing features** — activate just before tool-call syntax tokens, likely in late layers
5. **Inhibitory features** — suppress direct-answer generation

Whether category 2 exists is your most important finding. That is the difficulty modulation / capability self-knowledge hypothesis. Everything else is table stakes.

---

### Step 5: Map the Circuit Structure

#### 5a. Extract the Computational Graph

From your collection of attribution graphs across condition A stimuli, build an aggregate directed graph of feature interactions. Each node is a feature; each edge is a causal influence between features. Weight edges by frequency of appearance across graphs and by average attribution strength. Filter to edges that appear in at least 30% of tool-call graphs — this separates systematic circuit structure from prompt-specific noise.

Tell Claude Code: aggregate the saved JSON attribution graphs into a weighted directed networkx graph. Filter to edges above the 30% frequency threshold. Find the dominant paths from input-layer features to the tool-call-token output feature using all_simple_paths. Output both a JSON edge list and a visualization with nodes positioned by layer depth on the x-axis.

#### 5b. Identify the Circuit Stages

Based on Anthropic's methodology, look for a staged structure:

**Stage 1 (early layers): Context encoding** — features detecting tool schema presence; features encoding question type/domain.

**Stage 2 (middle layers): Routing computation** — features integrating schema availability with question type; capability-uncertainty features if difficulty modulation is real; features that distinguish "I can answer this" from "I need the tool." This is the stage your current paper's "routing layer" should correspond to, if it represents anything real.

**Stage 3 (late layers): Format preparation** — features preparing tool-call syntax; features suppressing direct-answer token generation.

The key empirical question is whether Stage 2 actually exists as a distinct computational step, or whether early context-encoding features connect directly to late format features with nothing in between. If the latter, the model is not routing in any deliberate sense — it is pattern-completing from schema presence to tool-call format. That would be an important finding in its own right.

---

### Step 6: Validate Causality at the Feature Level

This replaces your activation steering with something that actually validates the mechanism.

#### 6a. Feature-Level Perturbation (Not Direction-Level)

Instead of steering in a probe direction, intervene on specific individual features using the circuit-tracer library's patching interface. For each candidate routing feature, patch it to zero on tool-present prompts where the model would normally call the tool, and measure the change in tool-call probability. Then patch it to its typical activation level on tool-absent prompts where the model cannot call the tool, and measure whether tool-call probability increases. Both tests should pass for a feature to count as causally involved in routing.

Tell Claude Code: for each feature in your top-20 routing candidates, run feature-level patching in both directions (suppress on condition A, activate on condition C). Report delta probability of tool-call token for each feature, sorted by effect size.

#### 6b. Cascading Validation

The attribution graph predicts not just that a feature affects the output, but that it does so through specific downstream features. For each edge in your routing circuit, patch the source feature and measure whether the target feature activates as predicted. Correlation between predicted and measured effects across all edges is Anthropic's primary validation metric — they report this in the methods paper. You need to report it too.

Tell Claude Code: for the top 10 edges in the aggregated routing circuit by attribution weight, measure source->target activation effects via patching. Compute Pearson correlation between predicted edge weights and measured activation deltas. Report this as your circuit validity score.

#### 6c. Double Dissociation

This is the gold standard and what separates a circuit paper from a probing paper. Identify one schema-detection feature and one capability-uncertainty feature (if it exists). Then run four conditions:

- Suppress schema-detection on a hard tool-appropriate prompt -> tool-call probability should drop
- Suppress capability-uncertainty on a hard tool-appropriate prompt -> should also drop
- Suppress schema-detection on an easy tool-appropriate prompt -> smaller drop (model might not need the schema signal as much)
- Suppress capability-uncertainty on an easy tool-appropriate prompt -> minimal drop (model is confident, uncertainty feature wasn't driving routing)

This double dissociation confirms that the two feature types are functionally distinct and that capability-uncertainty is specifically involved in difficulty-sensitive routing.

---

### Step 7: Cross-Model Analysis (Done Right)

#### 7a. Normalize by Depth

Report routing feature layer positions as relative depth (layer / total_layers), not absolute layer numbers. Gemma-2-2B has 26 layers; Llama-3.2-1B has 16. Layer 11 in a 16-layer model is ~69% depth; layer 25 in a 26-layer model is ~96% depth. These are completely different positions in the network and must not be compared as raw numbers. Tell Claude Code to normalize all layer references to relative depth before any cross-model reporting.

#### 7b. Compare at the Feature Level, Not Direction Level

Rather than comparing cosine similarities across models, ask:

*Do models that are better at tool use have more "capability-uncertainty" features in their routing circuit? Do they have stronger connections between schema-detection and routing features?*

This requires:
1. Having a capability measure per model (rate of correct tool-call decisions)
2. Extracting routing circuit structure per model
3. Correlating circuit properties with capability

#### 7c. Negative Control Models

Explicitly include GPT2-XL and Pythia as **negative controls** with the hypothesis that they *should not* show a routing circuit. If your method finds a routing circuit in GPT2-XL, that is a validity problem with your method — not a finding about GPT2-XL's tool use.

---

### Step 8: The Difficulty Modulation Analysis (Done Right)

This is potentially your most important analysis. Here is how to do it properly.

#### 8a. Operationalize Difficulty

Difficulty for item *i* = 1 - P(correct | no tool, no schema), measured empirically by running the base model across your full stimulus set and scoring correctness. Bin into easy (below 0.3), medium (0.3-0.7), and hard (above 0.7). Do not pre-assign difficulty by intuition or by the arithmetic complexity of the expression — what matters is whether *this model* can answer *this question* without assistance. Tell Claude Code to run the no-schema, no-tool baseline pass first and produce difficulty scores before any attribution graph work begins.

#### 8b. Test Whether Capability-Uncertainty Features Modulate With Difficulty

For each item with the tool schema present, measure the activation of your candidate capability-uncertainty features (identified in Step 4). Test the Spearman correlation between item difficulty score and mean capability-uncertainty feature activation across stimuli. Report this per model and per task category. If the correlation is positive and significant, that is your difficulty modulation finding — stated as a correlation coefficient with a p-value, not as a figure with no statistics.

#### 8c. The Causal Test for Difficulty Modulation

Suppressing capability-uncertainty features on hard items (high difficulty score) should reduce tool-call probability more than suppressing the same features on easy items. Run this comparison via feature patching (patch feature to zero, measure delta tool-call probability). Report the mean delta for hard vs easy items with a t-test. This is the causal complement to the correlation in 8b — together they constitute a proper difficulty modulation finding.

---

### Step 9: Universality Analysis (Done Right)

Instead of cosine similarity across task categories, test whether the **same feature IDs** appear in routing circuits across task categories. For each of your 5 task categories, extract the routing candidate feature set from attribution graphs in that category. Count how many categories each feature appears in. Features appearing in 4 or 5 categories are universal routing features; features appearing in only 1 are task-specific. Report what the universal features represent (from Neuronpedia labels) and what the task-specific features represent — that taxonomy is the universality finding. High cosine similarity between probe directions, your current metric, cannot establish this because similar directions can arise from completely different underlying features.

---

### Step 10: What to Report

A correctly structured paper from this methodology would report:

1. **The routing circuit structure** — a graph showing feature -> feature connections from schema-detection through routing computation to tool-call generation, with named features

2. **Feature interpretations** — natural language descriptions of the key routing features, validated by max-activating examples

3. **Causal validation** — feature-level perturbation experiments showing that suppressing/activating specific features has the predicted downstream effects, with effect sizes and significance

4. **Difficulty modulation** — with actual correlation statistics, showing that capability-uncertainty features (if they exist) activate proportionally to item difficulty, and that their causal effect on routing is larger for hard items

5. **Universality** — identified at the feature level: these specific feature IDs appear in routing circuits across task categories, these do not

6. **Cross-model comparison** — normalized by depth, with models selected for having tool-use training, comparing circuit properties (not just direction similarity) to capability measures

7. **Failure analysis** — cases where the replacement model disagrees with the original, cases where routing is ambiguous, cases where the circuit analysis doesn't yield an interpretable structure

---

### Anthropic's Reproducible Code and Where to Find It

Everything you need is open-source. Use these in this order:

**Start here — no-code exploration:**
- **Neuronpedia hosted graph interface:** `neuronpedia.org/gemma-2-2b/graph` — generate and explore attribution graphs on any prompt in a browser. Do this before writing any code. It validates the tooling works on your prompts in 10 minutes.

**The canonical library:**
- **circuit-tracer repository:** `github.com/safety-research/circuit-tracer` — the official Anthropic-released library. Contains the replacement model builder, attribution graph generation, feature patching, and Neuronpedia API wrapper. README has current install instructions.
- **Demo notebook:** `github.com/safety-research/circuit-tracer/blob/main/demo.ipynb` — the Anthropic team's own worked examples on Gemma-2-2B and Llama-3.2-1B. This is the canonical starting point for any new analysis. The multi-step reasoning example in this notebook is the closest existing work to tool-use routing and should be your reference for what a correct attribution graph analysis looks like.

**The papers — read these before writing any analysis code:**
- **Methods paper** (how the tools work): `transformer-circuits.pub/2025/attribution-graphs/methods.html` — covers CLT training, replacement model construction, attribution graph building, pruning, and quantitative evaluation. Section on validation via perturbation experiments is directly applicable to your causal validation step.
- **Biology paper** (what findings look like): `transformer-circuits.pub/2025/attribution-graphs/biology.html` — applied to Claude 3.5 Haiku on multi-step reasoning, planning, and multilingual behavior. Read the case studies to understand what a complete mechanistic finding looks like: feature identification, labeling, circuit tracing, and perturbation validation all together.

**Transcoder weights:**
- **GemmaScope:** Pre-trained transcoders for all Gemma-2 sizes are hosted on Hugging Face under the `google/gemma-scope` organization. The circuit-tracer library loads them automatically.
- **Llama transcoders:** Available through the circuit-tracer library for Llama-3.2-1B specifically. No separate download required.

**Feature labeling:**
- **Neuronpedia feature explorer:** `neuronpedia.org/gemma-2-2b` — look up any feature by ID to see its auto-generated natural language label, max-activating examples from The Pile, and activation histogram. This is where you do feature interpretation. There is no substitute for reading the max-activating examples manually.

---

### Field Notes: What the Smoke Test Actually Found

These are empirical findings from running the smoke test on both models, which update the abstract methodology above with concrete results.

**Both models differentiate tool vs no-tool at the output level.** Llama: `{"` at 94.9% (tool) vs `To` at 84.9% (no-tool). Gemma with explicit_fc format: `{"` at 65.1% (tool) vs `3` at 99.1% (no-tool). The routing decision is real and the signal is strong enough to trace.

**Replacement model quality differs meaningfully between models.** Gemma completeness score: 0.84-0.86. Llama completeness score: 0.78-0.80. Gemma replacement score: 0.56. Llama replacement score: 0.34. Gemma's attribution graphs are more trustworthy — treat Llama feature-level claims as hypotheses until confirmed by auto-interpretation. Claims that survive in Gemma graphs with high completeness scores are the ones worth building the paper around.

**The feature count asymmetry before pruning is not informative.** Llama: 59,521 (tool) vs 44,390 (no-tool) active features before pruning; 995 vs 850 after. Gemma: 29,210 vs 14,514 before; 704 vs 639 after. The large pre-pruning difference collapses dramatically — the tool schema activates many weak features broadly, not a few strong routing features specifically. This means your routing signal lives in the high-attribution tail, and threshold selection determines whether you find it or drown in schema-encoding noise.

**Llama's layer distribution is the most promising result.** Tool-present features spread into mid-layers (8-12) with a peak there; no-tool features concentrate at layer 0. Features firing at position 57 (the final `\n\n` before generation — the decision point) in mid-to-late layers are exactly what Stage 2 routing computation should look like. This is structurally different from Gemma's current result where top features are layer-0 token detectors. After the Gemma prompt fix and threshold tightening, check whether Gemma shows a similar mid-layer distribution or a genuinely different computational structure.

**Gemma's native tools parameter is silently ignored.** The chat template drops it without warning or error. Always verify prompt format produces a different first token before running attribution graphs. If tool-present and tool-absent conditions produce identical first tokens, the experimental manipulation has failed and the attribution graphs are meaningless regardless of what they show.

**VRAM budget confirmed for 12GB GPUs.** lazy_encoder=True, lazy_decoder=True, offload=None. Peak: 4.9GB Llama / 8.0GB Gemma. Subprocess isolation between models prevents leaks. This configuration should be treated as required, not optional.
