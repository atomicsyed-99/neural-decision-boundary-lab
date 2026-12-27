import json
import math
import tempfile
import unittest
from pathlib import Path
from boundary import Network, bce, data, experiment, gradient_error, sigmoid, train

class Tests(unittest.TestCase):
    def test_stable_extremes(self):
        self.assertEqual(sigmoid(-1000),0)
        self.assertEqual(sigmoid(1000),1)
        self.assertEqual(bce(1000,0),1000)
        self.assertEqual(bce(-1000,1),1000)

    def test_gradients(self):
        for hidden in (0,4,12):
            m=Network(hidden)
            before=m.params.copy()
            self.assertLess(gradient_error(m,data(8,88)),1e-7)
            self.assertEqual(m.params,before)

    def test_forward_hand_calculation(self):
        m=Network(1,params=[1.,2.,0.5,3.,-0.25])
        z,h=m.forward(0.5,-0.5)
        self.assertEqual(h,[0.0])
        self.assertAlmostEqual(z,-0.25)

    def test_balanced_reproducible_splits(self):
        a,b,c=data(50,101),data(50,202),data(50,303)
        self.assertEqual(a,data(50,101))
        self.assertEqual(sum(y for _,_,y in a),25)
        self.assertFalse(set(a)&set(b) or set(a)&set(c) or set(b)&set(c))
        with self.assertRaises(ValueError):
            data(3,10)

    def test_checkpoint_roundtrip(self):
        m=Network(3)
        restored=Network.from_state(json.loads(json.dumps(m.state())))
        self.assertEqual(m.probability(1,2),restored.probability(1,2))
        with self.assertRaises(ValueError):
            Network(1,params=[float("nan")]*5)

    def test_checkpoint_no_worse_than_initial_validation(self):
        m=Network(4)
        t,v=data(64,17),data(32,18)
        initial=m.metrics(v)["bce"]
        fitted,e,curve=train(m,t,v,epochs=5)
        self.assertLessEqual(fitted.metrics(v)["bce"],initial)
        self.assertEqual(curve[e]["val_bce"],fitted.metrics(v)["bce"])

    def test_experiment_end_to_end(self):
        with tempfile.TemporaryDirectory() as path:
            report=experiment(path,epochs=80)
            winner=report["selected_mlp"]
            mlp=report["models"][winner]["test"]
            linear=report["models"]["linear"]["test"]
            self.assertGreaterEqual(mlp["accuracy"],0.92)
            self.assertGreater(mlp["accuracy"],linear["accuracy"]+0.25)
            self.assertLess(mlp["bce"],linear["bce"])
            self.assertEqual(sum(mlp[k] for k in ("tp","fp","tn","fn")),200)
            self.assertEqual(mlp["tp"]+mlp["fn"],100)
            checkpoint=Network.from_state(json.loads((Path(path)/"checkpoint.json").read_text()))
            self.assertEqual(checkpoint.metrics(data(200,303)),mlp)
            self.assertIn("<svg", (Path(path)/"decision-boundary.svg").read_text())

if __name__=="__main__":
    unittest.main()
