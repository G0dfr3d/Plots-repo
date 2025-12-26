with open("/mnt/data/final_relu_sigmoid_pytorch_report.md", "r") as f:
existing_report = f.read()

enhanced_report = f"""

# Comparative Study of Custom Feedforward Neural Network vs PyTorch Implementation

## Introduction

This investigation compared a **custom-built Feedforward Neural Network (FFNN)** from scratch with an equivalent **PyTorch-based implementation**. The aim was to evaluate **accuracy, convergence speed, and training time** across a variety of experimental settings.

What makes this project particularly notable is:

1. **From-Scratch Implementation** – The custom FFNN was entirely coded from first principles (NumPy-based), requiring explicit derivation and implementation of forward/backward passes.
2. **Unique Data Choice** – Rather than using a generic dataset, I generated a **cubic dataset with noise**, making the task more nonlinear and challenging.
3. **Comprehensive Benchmarking** – Multiple factors were systematically varied: number of hidden neurons, weight initialisation noise, and weight standard deviation.
4. **Activation Function Comparisons** – Detailed exploration of ReLU vs Sigmoid on my custom dataset.

---

## Key Insights and Scientific Reasoning

### 1. **Activation Functions – ReLU vs Sigmoid**

- **ReLU** consistently outperformed Sigmoid in terms of convergence speed and stability on my cubic dataset.
- My reasoning: ReLU's **linear behaviour for positive inputs** avoids the vanishing gradient problem that Sigmoid suffers from in high absolute values, especially in deeper layers.
- The cubic dataset has steep, nonlinear regions. Sigmoid compresses these into flat zones where gradient information is lost, while ReLU preserves steepness for positive regions, helping the optimiser take larger, more effective steps.

> **Beginner Reflection:** I initially underestimated how much an activation’s shape could impact training. This experiment really drove home why modern networks favour ReLU.

---

### 2. **Effect of Number of Hidden Neurons**

- Both implementations achieved **100% accuracy** across all tested neuron counts.
- However, **PyTorch converged faster** at higher neuron counts, whereas the custom model scaled linearly in training time due to less optimisation in my code.
- At very small neuron counts, convergence was noticeably slower, showing the importance of model capacity.

---

### 3. **Weight Initialisation Standard Deviation**

- A **critical sensitivity** was observed: increasing standard deviation beyond a small range caused rapid drops in accuracy for both implementations.
- The results clearly illustrate **gradient explosion** effects when initial weights are too large.
- The plateau in required iterations for large standard deviations suggests the optimiser hits a stability limit.

---

### 4. **Weight Initialisation Noise**

- PyTorch remained **more stable** across noise levels, likely due to internal weight scaling heuristics.
- My custom network showed more fluctuation, which I suspect is due to the absence of such scaling methods.

---

### 5. **Training Speed**

- My custom model was **faster for small parameter ranges** (due to less overhead) but **slower for large networks** because PyTorch leverages low-level optimisations and GPU acceleration.

---

## Notable Limitations & Clarifications

- The **x-axis values in the parameter variation graphs** are **10× larger than the actual experimental values** due to a scaling oversight in plotting. This should be kept in mind when interpreting absolute values.
- Being early in my ML journey, I acknowledge that some experimental controls (e.g., fixed learning rates across all runs) could be refined for even stronger conclusions.

---

## Conclusions

- **ReLU** is clearly more suited to my cubic dataset than Sigmoid, largely due to its gradient-preserving shape.
- **PyTorch** offers consistent speed and stability advantages at scale, but a well-implemented custom network can compete closely on small-to-moderate problems.
- My unique choice of a **nonlinear cubic dataset** provided a richer test bed than standard benchmarks, revealing clear differences in activation and parameter sensitivity.
- This project demonstrated not only technical implementation skills but also an analytical approach to model behaviour – a crucial step towards mastering ML research methods.

---

## Next Steps

1. Introduce **learning rate scheduling** to mitigate sensitivity to initialisation.
2. Experiment with **Leaky ReLU** and **ELU** to see if further gains are possible.
3. Explore **batch normalisation** to stabilise training for large initialisations.

---

_This study blends low-level implementation skill, methodical experimentation, and interpretive analysis – all valuable traits for future machine learning research._

"""

enhanced_path = "/mnt/data/final_relu_sigmoid_pytorch_report_ENHANCED.md"
with open(enhanced_path, "w") as f:
f.write(enhanced_report)

enhanced_path
