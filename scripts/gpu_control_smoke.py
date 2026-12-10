"""Bounded synthetic MAP-44M GPU Control integration check, not a research run."""
import json
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model_as_a_paper.model import ModelConfig, PaperLM  # noqa: E402


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This validation requires a real CUDA GPU")
    output = Path(os.environ["GPU_CONTROL_CHECKPOINT_DIR"])
    config = ModelConfig(**json.loads((ROOT / "configs/map44.json").read_text())["model"])
    torch.manual_seed(17)
    model = PaperLM(config).to("cuda").train()
    optimizer = torch.optim.AdamW(model.optimizer_groups(0.1), lr=0.0006)
    initial = final = None
    for step in range(10):
        # Deliberately synthetic tokens: this is not evidence of scientific training.
        tokens = torch.randint(config.vocab_size, (2, 65), device="cuda")
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(tokens[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), tokens[:, 1:].reshape(-1))
        loss.backward()
        optimizer.step()
        final = float(loss.detach())
        if initial is None:
            initial = final
        print(f"synthetic step={step + 1} loss={final:.6f}", flush=True)
    torch.cuda.synchronize()
    torch.save({"model": model.state_dict(), "model_config": config.to_dict(),
                "steps": 10, "data_kind": "synthetic", "purpose": "gpu-control-integration"},
               output / "checkpoint.pt")
    (output / "metrics.json").write_text(json.dumps({"steps": 10, "initial_loss": initial,
        "final_loss": final, "data_kind": "synthetic", "purpose": "gpu-control-integration"}))


if __name__ == "__main__":
    main()
