# Neural Decision Boundary Lab

**Why do neural networks need nonlinear activation functions?** Build a tiny network with no ML framework, derive the gradients yourself, see how the decision surface changes, and validate the claims with repeatable experiments.

![Linear versus nonlinear learned regions](results/decision-boundary.svg)

## Results (reproduced, seed 11)

| Model | Test accuracy (200) | Test binary cross-entropy | Noisier stress accuracy (200) | Stress BCE |
|---|---:|---:|---:|---:|
| Linear logit | 50.0% | 0.6931 | 50.0% | 0.6931 |
| 12-unit tanh MLP + SGD | 100.0% | 0.0703 | 91.5% | 0.2265 |
| 12-unit tanh MLP + momentum | 100.0% | 0.0091 | 92.5% | 0.2448 |

The MLP with momentum was selected **only** by validation BCE (epoch 79). Both MLPs classify every clean held-out point correctly, but the noisier independent stress set exposes mistakes. Momentum improved nominal held-out BCE but its stress BCE is worse than SGD despite two more correct predictions; accuracy and quality of confidence are different. These are deliberately simple synthetic rings, **not** evidence of production performance. The baseline picked epoch 0 (its best validation result), reflecting the lack of a useful linear boundary in this symmetric dataset.

## Quickstart

Python 3.12; no external packages or GPU required.

```bash
python boundary.py train --out results
python -m unittest discover -s tests -v
python boundary.py predict 0.2 0.2
python boundary.py predict 1.1 0.2
```

The last commands load the selected checkpoint and output probability of the outer ring. The original run predicts inner for the first point (p ≈ 0.0003), outer for the second (p ≈ 0.9838). Use a different output folder to preserve the committed experiment.

### Flow

```text
seeded rings ─→ training split ─→ affine → tanh → affine → single logit
                                 ↑                           ↓
                         mini-batch update ← gradients ← stable BCE
                               validation → select checkpoint
  independent test + noisier stress test ─→ metrics, SVG, checkpoint
```

Training/validation/test sizes: 600/200/200, separate fixed seeds 101/202/303. Stress: 200 separately seeded points at 3× coordinate noise (0.24 vs 0.08). All splits are balanced, generated independently, labels based on latent radius. No train-test reuse. The SVG visualizes the frozen test split and model predictions at sampled points; it does not plot training data.

## Course map

This is an original applied lab inspired by the public [AI Engineering from Scratch catalog](https://aiengineeringfromscratch.com/catalog), not a copied solution or proof of completing each full lesson.

| Lesson | Implemented slice | Evidence |
|---|---|---|
| [03.02 Multi-layer networks](https://aiengineeringfromscratch.com/learn/deep-learning-core/multi-layer-networks) | 2→12→1 explicit forward pass | hand-calculation test |
| [03.03 Backpropagation](https://aiengineeringfromscratch.com/learn/deep-learning-core/backpropagation) | Explicit derivatives for every weight/bias | finite-difference test |
| [03.04 Activation functions](https://aiengineeringfromscratch.com/learn/deep-learning-core/activation-functions) | tanh hidden units and stable sigmoid | linear/MLP ablation |
| [03.05 Loss functions](https://aiengineeringfromscratch.com/learn/deep-learning-core/loss-functions) | Stable BCE from logits | extreme-logit test |
| [03.06 Optimizers](https://aiengineeringfromscratch.com/learn/deep-learning-core/optimizers) | Mini-batch SGD and momentum | validation/loss curves |

Additional activations, losses, optimizers and the rest of each official lesson remain in the course backlog. The chain rule is a prerequisite; manual backprop is not a general autodiff framework. Xavier-style uniform initialization is used but initialization comparisons remain pending.

## Learn and revise

- [Concept notes](docs/concepts.md): derivation, numerical stability, model selection and confidence.
- [Exercise](docs/exercise.md): change the activation and measure the result without tuning on held-out data.
- [LinkedIn draft](docs/linkedin.md): ready-to-adapt project summary.
- [Metrics and curves](results/metrics.json), [checkpoint](results/checkpoint.json), [tests](tests/test_boundary.py).

The maximum absolute gradient-check discrepancy was 1.05e−11. Seven tests verify numerical stability, all parameter gradients in three architectures, hand-calculated forward pass, split reproducibility, checkpoint serialization, validation checkpointing, and complete training/evaluation.

**AI-assisted disclosure:** original educational implementation and documentation prepared with AI assistance for independent study and verification. This lab is not based on employer or customer data and is not a claim that the learner independently implemented or completed the official course.
