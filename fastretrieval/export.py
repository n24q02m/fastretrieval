"""Optional HuggingFace-id to ONNX export.

The runtime package stays onnxruntime-only; the heavy export dependencies
(torch, transformers) are imported lazily so importing this module does not
pull them in. They are NOT declared as an optional extra because the lib pins
``tokenizers``/``huggingface-hub`` versions in runtime locks — install them in
a throwaway env or use ``fastretrieval/convert/requirements.txt``::

    pip install torch transformers onnx
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

_MISSING_EXPORT_DEPS = (
    "ONNX export needs torch + transformers. Install them in a separate "
    "env: pip install torch transformers onnx"
)

_TASK_SPECS: dict[str, tuple[str, str, dict[int, str]]] = {
    "feature-extraction": (
        "AutoModel",
        "last_hidden_state",
        {0: "batch_size", 1: "sequence_length"},
    ),
    "text-classification": (
        "AutoModelForSequenceClassification",
        "logits",
        {0: "batch_size"},
    ),
    "causal-lm": (
        "AutoModelForCausalLM",
        "logits",
        {0: "batch_size", 1: "sequence_length"},
    ),
}


def export_to_onnx(
    model_id: str,
    output_dir: str,
    *,
    task: str = "feature-extraction",
    opset: int = 21,
) -> str:
    """Export an HF model + tokenizer to ONNX under ``output_dir``.

    Args:
        model_id: HuggingFace model id or local directory (e.g.
            ``"intfloat/multilingual-e5-base"``).
        output_dir: Directory to write ``onnx/model.onnx`` + tokenizer files.
        task: Export task: ``"feature-extraction"``, ``"text-classification"``,
            or ``"causal-lm"``.
        opset: ONNX opset version used by the exporter.

    Returns:
        The ``output_dir`` path containing the exported model.

    Raises:
        ImportError: If torch or transformers are not installed in the
            current environment. See ``fastretrieval/convert/requirements.txt``.
        ValueError: If ``task`` is not one of the supported export tasks.
    """
    try:
        import torch
        import transformers
        from torch import nn
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(_MISSING_EXPORT_DEPS) from exc

    spec = _TASK_SPECS.get(task)
    if spec is None:
        supported = ", ".join(sorted(_TASK_SPECS))
        raise ValueError(f"unsupported ONNX export task {task!r}; expected one of: {supported}")
    loader_name, output_name, output_axes = spec

    destination = Path(output_dir)
    onnx_dir = destination / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / "model.onnx"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model_cls = getattr(transformers, loader_name)
    model = model_cls.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        device_map="cpu",
    )
    if task == "causal-lm" and hasattr(model, "config"):
        model.config.use_cache = False
    model.eval()

    class _ExportWrapper(nn.Module):
        def __init__(self, inner: Any, field: str) -> None:
            super().__init__()
            self.inner = inner
            self.field = field

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            out = self.inner(input_ids=input_ids, attention_mask=attention_mask)
            return getattr(out, self.field)

    wrapper = _ExportWrapper(model, output_name).eval()
    dummy = tokenizer("hello world", return_tensors="pt")
    export_kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": [output_name],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            output_name: output_axes,
        },
        "opset_version": opset,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(onnx_path),
            **export_kwargs,
        )

    tokenizer.save_pretrained(str(destination))
    if hasattr(model, "config") and hasattr(model.config, "save_pretrained"):
        model.config.save_pretrained(str(destination))

    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX exporter did not write {onnx_path}")
    return output_dir
