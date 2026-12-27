Today’s AI engineering lab: why a neural network actually needs nonlinear activations.

I’m developing an AI-assisted, from-scratch learning series and built this experiment around concentric synthetic rings. A linear classifier achieved 50% held-out accuracy; a 12-unit tanh MLP reached 100% on the same clean holdout, with every analytic gradient checked numerically. Under stronger synthetic noise, accuracy fell to 92.5% for the validation-selected momentum model.

The takeaway: model capacity, gradient correctness and a realistic evaluation distribution all matter. The implementation uses only Python's standard library. It includes a visual decision boundary, reproducible metrics, tests, a saved inference checkpoint and a revision exercise.

https://github.com/atomicsyed-99/neural-decision-boundary-lab

#AIEngineering #MachineLearning #DeepLearning #BuildInPublic
