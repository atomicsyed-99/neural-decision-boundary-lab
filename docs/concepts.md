# Neural networks from first principles

## 1. Start with the problem, not the architecture

Imagine a sensor producing two numeric measurements. Class zero lies close to the origin; class one forms an outer ring. A binary linear classifier has probability sigmoid(w1*x1+w2*x2+b). Its 0.5 contour is a straight line. No straight line can keep a circular interior on one side while putting the surrounding ring on the other. A feature engineer could add x1²+x2² and make this trivially separable, but here the network must learn the nonlinear transformation.

## 2. Forward pass and shapes

For one two-dimensional point x, a hidden layer has W of shape (H,2) and bias b of length H. Compute a=Wx+b, h=tanh(a), and output z=v·h+c, with H output weights v and scalar bias c. The prediction p=sigmoid(z)=1/(1+exp(-z)). A network with H=12 has 3H+H+1=49 parameters. The baseline has only three.

Tanh maps arbitrary real inputs into (-1,1). Without a nonlinear activation, the product of two affine maps is another affine map; depth alone cannot learn the ring. The hidden units can learn soft half-plane features whose weighted combination approximates a curved boundary.

## 3. Stable binary cross-entropy

For label y in {0,1}, BCE is −y log(p)−(1−y)log(1−p). Direct computation can overflow exp or evaluate log(0). Rewrite the loss using the raw logit:

```text
L(z,y) = max(z,0) − y*z + log1p(exp(−abs(z)))
dL/dz  = sigmoid(z) − y
```

The argument to exp is never positive. When z=1000, y=0, loss is 1000: being confidently wrong incurs a substantial penalty. A negative logit predicts class zero.

## 4. Backprop by the chain rule

For one example, let delta = p−y.

```text
dL/dc     = delta
dL/dv[j]  = delta * h[j]
dL/da[j]  = delta * v[j] * (1−h[j]^2)
dL/dW[j,k]= dL/da[j] * x[k]
dL/db[j]  = dL/da[j]
```

Average the per-example gradients over a mini-batch before updating the parameters. Never update the output weights before computing the hidden-layer gradient: that would mix old and new parameters in one gradient calculation.

Numerical gradient check: perturb one parameter by ±ε and compare (L(θ+ε)−L(θ−ε))/(2ε) to the analytic derivative. Here ε=1e−5; the observed largest absolute gap was ≈1.05e−11. Numerical checks are diagnostic, not a training algorithm; each parameter requires two extra loss evaluations.

## 5. Optimizers

SGD: θ ← θ − ηg. Mini-batches make the gradient noisy but cheap. Momentum uses a running velocity u ← βu+g, θ ← θ−ηu. With β=0 this is exactly SGD. A persistently oriented gradient accumulates; alternating directions can cancel. This unnormalized velocity convention is intentional: the effective scale differs from an exponential moving average scaled by 1−β.

Both MLPs share identical data, initialization and shuffled batch orders. The experiment compares β=0 vs β=0.85 at the same learning rate, not the best possible tuned optimizers. Tanh can saturate; a very large initialization could leave gradients near zero. Xavier-style limits of sqrt(6/(fan_in+fan_out)) avoid excessively large initial activations, but don't guarantee convergence.

## 6. Evaluation and calibration

Validation loss determines the saved epoch and the selected MLP. Test is never passed into train(). Stress data uses greater noise; it is never used for selection. In the clean test, both nonlinear networks classified 200/200; on the stress set they made 17 and 15 errors, respectively. The momentum model's confidence was worse by BCE despite slightly higher accuracy. BCE measures how much probability was assigned to the true class, not just the thresholded decision.

Real systems require real labeled representative data, robust split design, calibration checks and monitoring. This small educational example has synthetic classes that are balanced and easily separable when noise is small. A radial feature is a strong handcrafted alternative, not tested by this baseline.

## Revision checklist

1. Explain the dimensionality of each tensor.
2. Derive dL/dz and the tanh derivative without looking.
3. Explain why a two-layer linear network is still linear.
4. Explain what validation does that test data must not do.
5. Explain why higher accuracy and worse BCE can coexist.
6. Re-run all tests with a fresh initialization seed, then document the difference without tuning on test results.
