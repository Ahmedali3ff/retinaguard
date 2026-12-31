"""Export to ONNX for the browser build and check it runs on CPU.

Two outputs: the 5 class logits and the final 7x7 feature map. The browser needs
the feature map so it can draw the Grad-CAM overlay without a backward pass.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from model import build_model

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "model"


class ExportNet(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        fmap, _, logits = self.model.features_and_logits(x)
        return fmap, logits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/tmp/rgfinetune_clean/state.pt")
    args = ap.parse_args()
    WEB.mkdir(parents=True, exist_ok=True)

    model = build_model(hidden=0, dropout=0.0, pretrained=False)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu")["model"])
    model.eval()
    net = ExportNet(model).eval()

    dummy = torch.randn(1, 3, 224, 224)
    fp32_path = WEB / "retinaguard_fp32.onnx"
    torch.onnx.export(net, dummy, str(fp32_path), input_names=["image"],
                      output_names=["fmap", "logits"], opset_version=17, dynamo=False)
    print(f"fp32 onnx {fp32_path.stat().st_size/1e6:.2f} MB")

    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed; skipping verification")
        return

    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    x = torch.randn(1, 3, 224, 224).numpy()
    outs = sess.run(None, {"image": x})
    with torch.no_grad():
        ref = net(torch.tensor(x))
    for name, o, r in zip(["fmap", "logits"], outs, ref):
        print(f"  {name} max abs diff {np.abs(o - r.numpy()).max():.2e}")

    # static QDQ int8 quantisation: dynamic quantisation cannot run Conv on CPU
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    class Reader(CalibrationDataReader):
        def __init__(self, paths, limit=120):
            from PIL import Image as _I
            from model import eval_transform as _et
            self.items = [{"image": _et(_I.open(p).convert("RGB")).unsqueeze(0).numpy()}
                          for p in paths[:limit]]
            self.i = 0

        def get_next(self):
            if self.i >= len(self.items):
                return None
            v = self.items[self.i]
            self.i += 1
            return v

    import csv as _csv
    rows = [r for r in _csv.DictReader(open(ROOT / "data" / "ddr_split_clean.csv")) if r["split"] == "train"]
    cal_paths = [Path("/tmp/rgcache/ddr") / r["image"] for r in rows[:120]]
    int8_path = WEB / "retinaguard_int8.onnx"
    quantize_static(str(fp32_path), str(int8_path), Reader(cal_paths),
                    quant_format=QuantFormat.QDQ, weight_type=QuantType.QInt8,
                    activation_type=QuantType.QUInt8)
    print(f"int8 onnx {int8_path.stat().st_size/1e6:.2f} MB")

    sess8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    outs8 = sess8.run(None, {"image": x})
    print(f"  int8 logits max abs diff {np.abs(outs8[1] - ref[1].numpy()).max():.3f}")

    # CPU latency, single thread, matching the deployment story
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess1 = ort.InferenceSession(str(int8_path), sess_options=so, providers=["CPUExecutionProvider"])
    for _ in range(2):
        sess1.run(None, {"image": x})
    times = []
    for _ in range(10):
        t = time.time()
        sess1.run(None, {"image": x})
        times.append((time.time() - t) * 1000)
    print(f"int8 CPU latency (1 thread): median {np.median(times):.1f} ms, "
          f"p90 {np.percentile(times, 90):.1f} ms")

    meta = torch.load(ROOT / "artifacts" / "retinaguard_finetuned_clean.pt", map_location="cpu")
    with open(WEB / "model_card.json", "w") as fh:
        json.dump({
            "input": {"name": "image", "shape": [1, 3, 224, 224], "normalisation":
                      {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}},
            "outputs": ["fmap (1,576,7,7)", "logits (1,5)"],
            "classes": ["No DR", "Mild", "Moderate", "Severe", "Proliferative"],
            "referable_from_grade": 2,
            "temperature": float(meta["temperature"]),
            "referral_threshold": float(meta["threshold"]),
            "sizes_mb": {"fp32": round(fp32_path.stat().st_size / 1e6, 2),
                         "int8": round(int8_path.stat().st_size / 1e6, 2)},
            "cpu_latency_ms_1thread_median": round(float(np.median(times)), 1),
        }, fh, indent=2)
    print("wrote web/model/model_card.json")


if __name__ == "__main__":
    main()
