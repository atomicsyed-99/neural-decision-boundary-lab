"""Tiny neural network: explicit forward and backward passes, no ML framework."""
from __future__ import annotations
import argparse
import json
import math
import random
from pathlib import Path

Point = tuple[float, float, int]


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    v = math.exp(z)
    return v / (1 + v)


def bce(z: float, label: int) -> float:
    # Stable binary cross-entropy from logits; no log(0).
    return max(z, 0.0) - label * z + math.log1p(math.exp(-abs(z)))


def data(n: int, seed: int, noise: float = 0.08) -> list[Point]:
    """Balanced synthetic rings; labels determined by latent radius."""
    if n <= 0 or n % 2:
        raise ValueError("n must be positive and even")
    if not math.isfinite(noise) or noise < 0:
        raise ValueError("noise must be finite and non-negative")
    rng = random.Random(seed)
    samples = []
    for i in range(n):
        y = i % 2
        radius = rng.uniform(0.12, 0.65) if y == 0 else rng.uniform(1.0, 1.45)
        a = rng.uniform(0, 2 * math.pi)
        samples.append((radius * math.cos(a) + rng.gauss(0, noise),
                        radius * math.sin(a) + rng.gauss(0, noise), y))
    rng.shuffle(samples)
    return samples


class Network:
    """For H>0: two inputs, H tanh hidden units, one linear logit.
    For H=0: a linear-logit baseline, using the identical objective.
    Flat parameters: [w1x,w1y,b1,..., w_out..., b_out].
    """
    def __init__(self, hidden=12, seed=11, params=None):
        if not isinstance(hidden, int) or hidden < 0:
            raise ValueError("hidden must be a non-negative integer")
        self.hidden = hidden
        rng = random.Random(seed)
        limit = math.sqrt(6 / (2 + hidden)) if hidden else 1.0
        if hidden:
            initial = []
            for _ in range(hidden):
                initial.extend([rng.uniform(-limit, limit),
                                rng.uniform(-limit, limit), 0.0])
            out_limit = math.sqrt(6 / (hidden + 1))
            initial.extend(rng.uniform(-out_limit, out_limit) for _ in range(hidden))
            initial.append(0.0)
        else:
            initial = [0.0, 0.0, 0.0]
        self.params = initial if params is None else list(params)
        if len(self.params) != len(initial) or not all(math.isfinite(v) for v in self.params):
            raise ValueError("invalid model parameters")

    def forward(self, x1, x2):
        if not self.hidden:
            w1, w2, b = self.params
            return w1*x1 + w2*x2 + b, []
        h = [math.tanh(self.params[3*j]*x1 + self.params[3*j+1]*x2
                       + self.params[3*j+2]) for j in range(self.hidden)]
        z = self.params[-1] + sum(self.params[3*self.hidden+j]*h[j]
                                  for j in range(self.hidden))
        return z, h

    def probability(self, x1, x2):
        return sigmoid(self.forward(x1, x2)[0])

    def loss_grad(self, batch):
        if not batch:
            raise ValueError("empty batch")
        g = [0.0] * len(self.params)
        loss = 0.0
        for x1, x2, y in batch:
            z, h = self.forward(x1, x2)
            loss += bce(z, y)
            dz = sigmoid(z) - y
            g[-1] += dz
            if not self.hidden:
                g[0] += dz*x1
                g[1] += dz*x2
                continue
            for j, hj in enumerate(h):
                k = 3*self.hidden + j
                g[k] += dz * hj
                da = dz * self.params[k] * (1 - hj*hj)
                g[3*j] += da*x1
                g[3*j+1] += da*x2
                g[3*j+2] += da
        return loss/len(batch), [v/len(batch) for v in g]

    def metrics(self, samples):
        if not samples:
            raise ValueError("empty samples")
        tp = fp = tn = fn = 0
        loss = 0.0
        for x1, x2, y in samples:
            z, _ = self.forward(x1, x2)
            loss += bce(z, y)
            pred = z >= 0
            if y and pred:
                tp += 1
            elif y:
                fn += 1
            elif pred:
                fp += 1
            else:
                tn += 1
        return {"accuracy": (tp+tn)/len(samples), "bce": loss/len(samples),
                "tp": tp, "fp": fp, "tn": tn, "fn": fn}

    def state(self):
        return {"hidden": self.hidden, "params": self.params.copy()}

    @classmethod
    def from_state(cls, state):
        return cls(hidden=state["hidden"], params=state["params"])


def train(model, train_set, val_set, epochs=80, lr=0.12, momentum=0.0, batch_size=32, seed=19):
    """Mini-batch SGD or momentum; checkpoint selected on validation BCE only."""
    if epochs <= 0 or lr <= 0 or not 0 <= momentum < 1 or batch_size <= 0:
        raise ValueError("invalid optimizer settings")
    if not train_set or not val_set:
        raise ValueError("training and validation data required")
    rng = random.Random(seed)
    velocity = [0.0] * len(model.params)
    best = model.state()
    best_val = model.metrics(val_set)["bce"]
    best_epoch = 0
    curve = [{"epoch": 0, "train_bce": model.metrics(train_set)["bce"],
              "val_bce": best_val}]
    for epoch in range(1, epochs+1):
        shuffled = list(train_set)
        rng.shuffle(shuffled)
        for start in range(0, len(shuffled), batch_size):
            _, grad = model.loss_grad(shuffled[start:start+batch_size])
            for j, v in enumerate(grad):
                velocity[j] = momentum*velocity[j] + v
                model.params[j] -= lr*velocity[j]
        val = model.metrics(val_set)["bce"]
        curve.append({"epoch": epoch, "train_bce": model.metrics(train_set)["bce"],
                      "val_bce": val})
        if val < best_val:
            best_val, best_epoch, best = val, epoch, model.state()
    return Network.from_state(best), best_epoch, curve


def gradient_error(model, batch, step=1e-5):
    """Central differences compared to explicit derivatives for every parameter."""
    _, analytic = model.loss_grad(batch)
    errors = []
    for j, param in enumerate(model.params.copy()):
        try:
            model.params[j] = param+step
            plus = model.loss_grad(batch)[0]
            model.params[j] = param-step
            minus = model.loss_grad(batch)[0]
        finally:
            model.params[j] = param
        errors.append(abs(analytic[j] - (plus-minus)/(2*step)))
    return max(errors)


def decision_svg(models, points, destination):
    """Generate a self-contained, two-panel decision-region diagram."""
    grid = 64
    size = 288
    lo, hi = -1.65, 1.65
    colors = ("#dbeafe", "#fed7aa")
    strokes = ("#1d4ed8", "#c2410c")
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 410" role="img">',
              '<title>Learned decision regions: linear vs MLP</title>',
              '<rect width="720" height="410" rx="14" fill="#f8fafc"/>',
              '<text x="360" y="29" font-family="sans-serif" font-size="20" text-anchor="middle" fill="#0f172a">A straight line cannot separate concentric rings</text>']
    for k, (name, model) in enumerate(models):
        x0, y0 = 46 + k*340, 76
        pieces.append(f'<text x="{x0+size/2}" y="61" font-family="sans-serif" font-size="16" text-anchor="middle" fill="#334155">{name}</text>')
        cell = size/grid
        # Run-length encoding keeps the SVG small without changing the sampling grid.
        for i in range(grid):
            y = hi-(i+0.5)*(hi-lo)/grid
            labels = [int(model.probability(lo+(j+0.5)*(hi-lo)/grid, y) >= 0.5)
                      for j in range(grid)]
            start = 0
            for j in range(1, grid+1):
                if j == grid or labels[j] != labels[start]:
                    color = colors[labels[start]]
                    pieces.append(f'<rect x="{x0+start*cell:.2f}" y="{y0+i*cell:.2f}" width="{(j-start)*cell:.2f}" height="{cell:.2f}" fill="{color}"/>')
                    start = j
        for x,y,label in points:
            px = x0+(x-lo)/(hi-lo)*size
            py = y0+(hi-y)/(hi-lo)*size
            pieces.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="2.3" fill="{strokes[label]}" stroke="white" stroke-width=".6"/>')
        pieces.append(f'<rect x="{x0}" y="{y0}" width="{size}" height="{size}" fill="none" stroke="#94a3b8"/>')
    pieces.append('<text x="360" y="390" text-anchor="middle" font-family="sans-serif" font-size="13" fill="#334155">Blue = inner class · Orange = outer class · dots = held-out samples</text></svg>')
    Path(destination).write_text("\n".join(pieces), encoding="utf-8")


def experiment(out, epochs=80):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sets = {name:data(n, seed) for name,n,seed in
            [("train",600,101),("validation",200,202),("test",200,303)]}
    configs = [("linear",0,0.0), ("mlp_sgd",12,0.0), ("mlp_momentum",12,0.85)]
    report = {"data": {"train":600,"validation":200,"test":200,
                       "split_seeds":[101,202,303]},
              "training": {"epochs":epochs,"lr":0.12,"batch_size":32,
                           "initialization_seed":11,"shuffle_seed":19},
              "gradient_max_abs_error":gradient_error(Network(), sets["train"][:5]),
              "models":{}}
    models = {}
    for name,h,m in configs:
        fitted, selected, curve = train(Network(h), sets["train"], sets["validation"],
                                         epochs=epochs, momentum=m)
        report["models"][name] = {"hidden":h,"momentum":m,"selected_epoch":selected,
                                  "validation":fitted.metrics(sets["validation"]),
                                  "curve":curve}
        models[name] = fitted
    # Predeclared selection rule: minimum validation BCE among MLP optimizers.
    winner = min(("mlp_sgd","mlp_momentum"),
                 key=lambda key: report["models"][key]["validation"]["bce"])
    report["selected_mlp"] = winner
    stress = data(200, 404, noise=0.24)
    report["stress"] = {"n":200, "seed":404, "noise_std":0.24, "purpose":"higher measurement noise; no training or model selection"}
    for name, fitted in models.items():
        report["models"][name]["test"] = fitted.metrics(sets["test"])
        report["models"][name]["stress"] = fitted.metrics(stress)
    (out/"metrics.json").write_text(json.dumps(report, indent=2)+"\n")
    (out/"checkpoint.json").write_text(json.dumps(models[winner].state(), indent=2)+"\n")
    decision_svg([("Linear baseline",models["linear"]), ("Nonlinear MLP", models[winner])],
                 sets["test"], out/"decision-boundary.svg")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("train")
    run.add_argument("--out", default="results")
    run.add_argument("--epochs", type=int, default=80)
    predict = sub.add_parser("predict")
    predict.add_argument("x", type=float)
    predict.add_argument("y", type=float)
    predict.add_argument("--checkpoint", default="results/checkpoint.json")
    args = parser.parse_args()
    if args.command == "train":
        result = experiment(args.out,args.epochs)
        print(json.dumps({k:v["test"] for k,v in result["models"].items()},indent=2))
    else:
        if not math.isfinite(args.x) or not math.isfinite(args.y):
            parser.error("coordinates must be finite")
        model = Network.from_state(json.loads(Path(args.checkpoint).read_text()))
        p = model.probability(args.x, args.y)
        print(json.dumps({"outer_probability":p,"class":int(p>=0.5)}))


if __name__ == "__main__":
    main()
