# Weight decay under OrthoGrad: grokking, then collapse

A small CPU-only study of how weight decay strength λ changes training on modular addition when the
optimizer is **OrthoGrad + AdamW**. OrthoGrad removes the part of each gradient that points along the weights.

**Short version:** under OrthoGrad, weight decay barely changes *when* the model learns. What it
changes is how long the model keeps working. Once the norm is shrinking, the gradient can no longer
push it back up. Every run with λ ≥ 0.03 eventually collapses to chance accuracy, at roughly the same
weight norm (about 15.6), after about 630/λ steps.

## Setup

| | |
|---|---|
| Task | (a + b) mod 53, all 2,809 pairs, 40% (1,124) used for training |
| Model | 1-layer transformer, d_model 64, 4 heads, MLP width 256, ReLU, no LayerNorm, about 56.5k parameters. Only the "=" position is computed past the keys and values, which gives exactly the same outputs as computing every position. |
| Optimizer | OrthoGrad wrapping AdamW: lr 1e-3, β = (0.9, 0.99), ε = 1e-25 (the official OrthoGrad defaults), decoupled weight decay λ |
| Training | full batch, float32, CPU (one thread per run, pinned to performance cores) |
| Sweep | λ ∈ {0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0} × 10 seeds, plus λ = 0 × 3 seeds. Step cap 2 × 600/λ (60k for λ = 0). |

A seed sets both the train/test split and the initial weights.

**Milestones measured:**

| Milestone | Definition |
|---|---|
| Low train loss | train loss < 0.1 |
| Grokked | test accuracy ≥ 99% |
| Collapse | test accuracy falls below 50% for good |

## Observations

![Weight decay vs. steps to each milestone](plots/milestones.png)

1. **Fitting and grokking barely depend on λ.**
   - Low train loss: median about 260 steps from λ = 0.01 to 0.4.
   - Grokking: median 645 steps at λ = 0.01, 325 at λ = 0.7.
   - The grokking delay is short (tens to hundreds of steps) and depends more on the seed than on λ.

2. **Every run with λ ≥ 0.03 collapses, at about 630/λ steps.**
   - For λ = 0.03–1, test accuracy falls below 50% at about 630/λ steps, the dashed line.
   - This part is largely expected. OrthoGrad stops the gradient from growing the weights, so the norm mostly just decays.
   - At λ = 0.01, only 3 of 10 runs collapse within 120k steps, and later than 630/λ. The small push that grows the norm (see 4) matters more when decay is weak.

3. **The collapse happens at the same weight norm for every λ.**
   - Test accuracy drops below 90% at a norm of about 17–18.6, below 50% at about 15.6 (range 14.6–17.9), and reaches near chance by about 13.
   - Measured by norm, a slow collapse at small λ and a fast one at large λ look the same. λ only sets how fast the norm gets there.
   - Every weight tensor ends at about half its starting norm at the collapse, whatever λ is. The exception is the embedding, whose value at the collapse depends on λ.

4. **Without decay, softmax collapse appears instead.**
   - At λ = 0 the norm still grows (26 → 31–33 over 60k steps), because Adam's per-coordinate scaling makes the step not quite perpendicular to the weights.
   - By the end, 32–74% of training examples hit softmax collapse: their correct-class probability rounds to exactly 1.0 in float32, so their gradient is exactly zero.
   - With any λ ≥ 0.01, the share is 0%.

5. **At large λ, learning races the decay.**
   - At λ = 1 the collapse comes at about 650 steps, while learning needs 250–300.
   - Only 1 of 10 runs at λ = 1 reaches 99% test accuracy. The rest peak at 70–98% and then collapse.

### Shrinking trained models by hand

Multiplying every weight by c with no training is weight decay without the gradient. Comparing that
with real training separates a pure scale effect from what training does.

![Hand-shrunk models vs. training](plots/shrink_uniform.png)

| Model (5 seeds each) | Test < 90% at norm | Test < 50% at norm |
|---|---|---|
| Trained 2,000 steps at λ = 0 (norm about 27), then shrunk by hand | 22.4 | 20.5 |
| Trained 3,000 steps at λ = 0.1 (norm about 20), then shrunk by hand | 18.5 | 17.4 |
| Real training with decay | about 17.5 | 15.6 |

6. **The collapse is not a pure scale effect.**
   - Any fixed set of trained weights breaks after losing only about 15–25% of its norm.
   - During training, the gradient keeps rearranging the weights, so the breaking point follows the norm downward. The λ = 0.1 model, already shrunk by training, breaks at 17.4 instead of 20.5.
   - The collapse at about 15.6 is where that rearranging can no longer keep up. Training delays the collapse; it doesn't cause it.

![Per-tensor sensitivity](plots/shrink_per_tensor.png)

7. **The fragile parts are the embedding and the attention output.**
   - Shrinking one tensor at a time, the embedding (breaks at c ≈ 0.4–0.65) and W_V / W_O (0.3–0.65) fail first.
   - The MLP and the unembedding tolerate almost any shrinking. For the unembedding this is by construction: scaling it doesn't change which answer is largest.
   - Pairs that multiply together give identical results (W_Q with W_K, W_V with W_O), as expected.

## Limitations

- **One configuration only:** one task, one p, one model size, one learning rate, one training fraction.
- **No plain AdamW baseline** so the collapse isn't yet shown to be specific to OrthoGrad.
- **The per-tensor results describe what breaks, not why.**
