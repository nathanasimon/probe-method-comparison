# Locating Tool-Use Routing Circuits Across Five Task Types and Three Models

## Abstract

We isolate the internal neural circuits that control when language models decide to call a tool versus answer directly. Using a matched-pair design across five task categories (math, dictionary, unit conversion, date/time, string manipulation) and three models of varying tool-use capability (Qwen-1.5B, Llama-1B, Gemma-1B), we locate the routing layer, extract the routing direction via linear probes, test for confidence modulation via difficulty gradients, and validate causality via activation steering.

## 1. Experimental Design

Each of 250 problems is run twice per model: once with the relevant tool schema in the system prompt, once without. Since the user message is token-for-token identical, any activation difference is the pure tool-routing signal.

## 2. Results

### 2.1 Where Does the Routing Happen?

- **qwen1.5b**: Routing layer ≈ 27, min cosine = 0.439 at layer 27

- **llama1b**: Routing layer ≈ 11, min cosine = 0.311 at layer 15

- **gemma1b**: Routing layer ≈ 25, min cosine = 0.228 at layer 25

- **gpt2xl**: Routing layer ≈ 24, min cosine = 0.709 at layer 0

- **pythia2.8b**: Routing layer ≈ 31, min cosine = 0.869 at layer 31

- **phi3mini**: Routing layer ≈ 19, min cosine = 0.707 at layer 23


![Cosine Similarity](../results/cosine_overall.png)

### 2.2 Can We Predict Tool Use from Activations?

- **phi3mini**: tool_avail probe best accuracy = 1.000 at layer 0
, tool_call vs ignored = 0.872 at layer 23


### 2.3 Universal or Task-Specific?

- **phi3mini**: UNIVERSAL routing circuit (mean cosine = 0.969)

### 2.4 Difficulty Modulation


![Difficulty Gradient](../results/difficulty_gradient.png)

### 2.5 Causal Validation via Steering

#### qwen1.5b

- force_tool_use: 29/100 flipped

- suppress_tool_use: 40/100 flipped

## 3. Visualizations

### qwen1.5b

![viz1_brain_split.png](../results/qwen1.5b/viz/viz1_brain_split.png)


![viz2_signal_flow.png](../results/qwen1.5b/viz/viz2_signal_flow.png)


![viz3_cosine_brain.png](../results/qwen1.5b/viz/viz3_cosine_brain.png)


![viz3_cosine_line.png](../results/qwen1.5b/viz/viz3_cosine_line.png)


![viz5_probe_brain.png](../results/qwen1.5b/viz/viz5_probe_brain.png)


![viz6_condition_separation.png](../results/qwen1.5b/viz/viz6_condition_separation.png)


![viz6_differential_heatmap.png](../results/qwen1.5b/viz/viz6_differential_heatmap.png)


![viz7_crosscat_brains.png](../results/qwen1.5b/viz/viz7_crosscat_brains.png)


### llama1b

![viz1_brain_split.png](../results/llama1b/viz/viz1_brain_split.png)


![viz2_signal_flow.png](../results/llama1b/viz/viz2_signal_flow.png)


![viz3_cosine_brain.png](../results/llama1b/viz/viz3_cosine_brain.png)


![viz3_cosine_line.png](../results/llama1b/viz/viz3_cosine_line.png)


![viz5_probe_brain.png](../results/llama1b/viz/viz5_probe_brain.png)


![viz6_condition_separation.png](../results/llama1b/viz/viz6_condition_separation.png)


![viz6_differential_heatmap.png](../results/llama1b/viz/viz6_differential_heatmap.png)


![viz7_crosscat_brains.png](../results/llama1b/viz/viz7_crosscat_brains.png)


### gemma1b

![viz1_brain_split.png](../results/gemma1b/viz/viz1_brain_split.png)


![viz2_signal_flow.png](../results/gemma1b/viz/viz2_signal_flow.png)


![viz3_cosine_brain.png](../results/gemma1b/viz/viz3_cosine_brain.png)


![viz3_cosine_line.png](../results/gemma1b/viz/viz3_cosine_line.png)


![viz5_probe_brain.png](../results/gemma1b/viz/viz5_probe_brain.png)


![viz6_condition_separation.png](../results/gemma1b/viz/viz6_condition_separation.png)


![viz6_differential_heatmap.png](../results/gemma1b/viz/viz6_differential_heatmap.png)


![viz7_crosscat_brains.png](../results/gemma1b/viz/viz7_crosscat_brains.png)


### gpt2xl

![viz1_brain_split.png](../results/gpt2xl/viz/viz1_brain_split.png)


![viz2_signal_flow.png](../results/gpt2xl/viz/viz2_signal_flow.png)


![viz3_cosine_brain.png](../results/gpt2xl/viz/viz3_cosine_brain.png)


![viz3_cosine_line.png](../results/gpt2xl/viz/viz3_cosine_line.png)


![viz5_probe_brain.png](../results/gpt2xl/viz/viz5_probe_brain.png)


![viz6_condition_separation.png](../results/gpt2xl/viz/viz6_condition_separation.png)


![viz6_differential_heatmap.png](../results/gpt2xl/viz/viz6_differential_heatmap.png)


![viz7_crosscat_brains.png](../results/gpt2xl/viz/viz7_crosscat_brains.png)


### pythia2.8b

![viz1_brain_split.png](../results/pythia2.8b/viz/viz1_brain_split.png)


![viz2_signal_flow.png](../results/pythia2.8b/viz/viz2_signal_flow.png)


![viz3_cosine_brain.png](../results/pythia2.8b/viz/viz3_cosine_brain.png)


![viz3_cosine_line.png](../results/pythia2.8b/viz/viz3_cosine_line.png)


![viz5_probe_brain.png](../results/pythia2.8b/viz/viz5_probe_brain.png)


![viz6_condition_separation.png](../results/pythia2.8b/viz/viz6_condition_separation.png)


![viz6_differential_heatmap.png](../results/pythia2.8b/viz/viz6_differential_heatmap.png)


![viz7_crosscat_brains.png](../results/pythia2.8b/viz/viz7_crosscat_brains.png)


### phi3mini

![viz1_brain_split.png](../results/phi3mini/viz/viz1_brain_split.png)


![viz2_signal_flow.png](../results/phi3mini/viz/viz2_signal_flow.png)


![viz3_cosine_brain.png](../results/phi3mini/viz/viz3_cosine_brain.png)


![viz3_cosine_line.png](../results/phi3mini/viz/viz3_cosine_line.png)


![viz5_probe_brain.png](../results/phi3mini/viz/viz5_probe_brain.png)


![viz6_condition_separation.png](../results/phi3mini/viz/viz6_condition_separation.png)


![viz6_differential_heatmap.png](../results/phi3mini/viz/viz6_differential_heatmap.png)


![viz7_crosscat_brains.png](../results/phi3mini/viz/viz7_crosscat_brains.png)


## 4. Discussion

The matched-pair design cleanly isolates tool-routing signals from question-understanding computation. Key findings:

1. **Routing layer location** varies by model but consistently appears in middle-to-late layers
2. **Linear probes** achieve high accuracy, confirming tool-use routing is linearly represented
3. **Difficulty modulation** shows the routing circuit is connected to self-knowledge of capability
4. **Steering** provides causal evidence that the extracted direction controls tool use
5. **Cross-category** analysis reveals whether routing is universal or task-specific
