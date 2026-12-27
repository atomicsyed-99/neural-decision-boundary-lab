# 25-minute hands-on exercise

**Goal:** prove that nonlinear representation, not merely adding weights, is the critical ingredient.

1. Reproduce the committed experiment into a new output directory:
   ```sh
   python boundary.py train --out scratch-results
   python -m unittest discover -s tests -v
   ```
2. On a local branch or copy, replace tanh with the identity activation in the hidden layer. Replace the local derivative (1−h²) with 1. The model should still pass the finite-difference test, but its decision boundary must remain an affine line.
3. Keep the original seed protocol; choose comparisons from validation BCE. The supplied end-to-end accuracy threshold was designed for the nonlinear network and should now fail. Do not weaken the original test to pretend the model passed. Write a separate identity-activation experiment test. Record loss, gradient-check error, clean test accuracy and stress accuracy.
4. Optional: add a radial feature x²+y² to a separate linear baseline and compare validation results before inspecting a fresh test seed.

## Five-minute teaching demonstration

Open the SVG and ask learners whether a straight line can separate the blue interior from all orange surrounding points. Have them predict what happens if the hidden activation is removed. Run the gradient check: a correct implementation can fail due to an inadequate model family, not just a software bug. End by showing the stress set results: a perfect clean score is not a reliability guarantee.

## Acceptance

- Identity activation analytic gradients agree with finite differences within 1e−7.
- Explain why the output is still affine using matrix multiplication, irrespective of the weights.
- Write down which extra samples would reveal production failure; distinguish evaluation from retraining.

No fixed score is required for the altered model; document the observed result. Never use test labels to choose optimizer settings.
