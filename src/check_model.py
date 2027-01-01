"""Check that the exported ONNX and its model card agree with each other.

Run in CI and locally: it fails if the shipped graph, the card, the head weights
or the results the README quotes drift apart.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "model"


def fail(msg: str) -> None:
    print(f"FAIL {msg}")
    sys.exit(1)


def main() -> None:
    card = json.load(open(WEB / "model_card.json"))
    model = onnx.load(str(WEB / "retinaguard.onnx"))
    graph = model.graph

    inputs = [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in graph.input]
    outputs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in graph.output]
    if inputs != [(card["input"]["name"], card["input"]["shape"])]:
        fail(f"input {inputs} does not match the card {card['input']}")
    if [o[0] for o in outputs] != ["fmap", "logits"]:
        fail(f"unexpected outputs {outputs}")
    if outputs[1][1] != [1, len(card["classes"])]:
        fail(f"logit shape {outputs[1][1]} does not match {len(card['classes'])} classes")

    params = sum(numpy_helper.to_array(t).size for t in graph.initializer)
    if not 0.5e6 < params < 2e6:
        fail(f"parameter count {params} is outside the documented range")

    head = json.load(open(WEB / "head_weights.json"))
    if np.array(head["W"]).shape != (len(card["classes"]), outputs[0][1][1]):
        fail(f"head weights {np.array(head['W']).shape} do not match the feature map")

    metrics = json.load(open(ROOT / "results" / "finetuned_clean_metrics.json"))
    for key, path in [("test_auc", ("test", "referral", "auc")),
                      ("test_qwk", ("test", "five_class", "quadratic_weighted_kappa"))]:
        want = round(metrics[path[0]][path[1]][path[2]], 4)
        got = card["metrics"][key]
        if abs(want - got) > 1e-4:
            fail(f"card {key}={got} but results say {want}")

    by_source = json.load(open(ROOT / "results" / "finetuned_clean_by_source.json"))
    if abs(by_source["auc"] - round(metrics["test"]["referral"]["auc"], 4)) > 1e-4:
        fail("by-source report disagrees with the test metrics")

    print(f"OK {params:,} parameters, outputs {[o[0] for o in outputs]}, "
          f"card matches results (AUC {card['metrics']['test_auc']})")


if __name__ == "__main__":
    main()
