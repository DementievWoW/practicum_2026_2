import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

import rule_hints
from tcn import TCN


class PredictTest(unittest.TestCase):
    def test_checkpoint_selects_feature_schema(self):
        import predict_cpu

        with tempfile.TemporaryDirectory() as directory:
            for schema, channels in (("legacy", len(rule_hints.CHANNELS)),
                                     ("typed", 3 * len(rule_hints.TYPED_CLASSES))):
                path = Path(directory) / f"{schema}.pt"
                model = TCN(48)
                model.enable_rule_hints(channels)
                torch.save({"model": model.state_dict()}, path)
                from unittest.mock import patch
                with patch.object(torch, "set_num_interop_threads"):
                    predict_cpu.initialize(path, 48, 1)
                _, output = predict_cpu.infer([("row", "Имя: Ирина")])
                self.assertEqual(output[0][0], "row")

    def test_same_nonempty_spans_in_input_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = TCN(48)
            with torch.no_grad():
                model.head[-1].weight.zero_()
                model.head[-1].bias.zero_()
                model.head[-1].bias[1] = 10
            checkpoint = root / "test.pt"
            torch.save({"model": model.state_dict()}, checkpoint)
            input_path = root / "input.jsonl"
            texts = ["Мира 🧪", "", "Lee", "a\r\nb", "О", "Ник"]
            rows = [{"id": f"row-{i}", "text": text} for i, text in enumerate(texts)]
            input_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            outputs = []
            for workers in (1, 2):
                output = root / f"result-{workers}.jsonl"
                subprocess.run([
                    sys.executable, str(Path(__file__).with_name("predict_cpu.py")),
                    "--checkpoint", str(checkpoint), "--input", str(input_path),
                    "--out", str(output), "--workers", str(workers),
                    "--threads", "2",
                ], check=True, capture_output=True, text=True)
                outputs.append([json.loads(line) for line in output.read_text().splitlines()])
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual([row["id"] for row in outputs[0]], [row["id"] for row in rows])
            for row, text in zip(outputs[0], texts, strict=True):
                self.assertEqual(row["entities"], [
                    {"start": i, "end": i + 1, "type": "ФАМИЛИЯ"} for i in range(len(text))
                ])


if __name__ == "__main__":
    unittest.main()
