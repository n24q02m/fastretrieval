"""Tests for the optional HF-id to ONNX export helper."""

import contextlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from fastretrieval.export import export_to_onnx

_HAS_EXPORT_DEPS = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


def test_export_without_extra_raises_helpful_error(tmp_path):
    with (
        patch.dict("sys.modules", {"torch": None}),
        pytest.raises(ImportError, match=r"torch \+ transformers"),
    ):
        export_to_onnx("sentence-transformers/all-MiniLM-L6-v2", str(tmp_path))


def test_export_rejects_unsupported_task(tmp_path):
    fake_torch = SimpleNamespace(
        float32="float32",
        no_grad=MagicMock(),
        nn=SimpleNamespace(Module=object),
        onnx=SimpleNamespace(export=MagicMock()),
    )
    fake_transformers = SimpleNamespace(AutoTokenizer=MagicMock())
    with (
        patch.dict("sys.modules", {"torch": fake_torch, "transformers": fake_transformers}),
        pytest.raises(ValueError, match="unsupported ONNX export task"),
    ):
        export_to_onnx("mock/model", str(tmp_path), task="unknown-task")


@pytest.mark.parametrize(
    ("task", "loader_attr", "output_name"),
    [
        ("feature-extraction", "AutoModel", "last_hidden_state"),
        ("text-classification", "AutoModelForSequenceClassification", "logits"),
        ("causal-lm", "AutoModelForCausalLM", "logits"),
    ],
)
def test_export_mocked(tmp_path, task, loader_attr, output_name):
    """Test export_to_onnx by mocking torch and transformers."""
    output_dir = str(tmp_path / "exported")

    class FakeModule:
        def eval(self):
            return self

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    fake_inner = MagicMock()
    fake_inner.config = SimpleNamespace(use_cache=True, save_pretrained=MagicMock())
    fake_inner.eval.return_value = fake_inner
    fake_inner.return_value = SimpleNamespace(
        last_hidden_state="last_hidden_state", logits="logits"
    )

    fake_tokenizer = MagicMock()
    fake_tokenizer.return_value = {"input_ids": "ids", "attention_mask": "mask"}

    def fake_export(module, args, path, **kwargs):
        assert module(*args) == output_name
        assert kwargs["output_names"] == [output_name]
        assert kwargs["opset_version"] == 21
        assert kwargs["dynamo"] is False
        Path(path).write_bytes(b"onnx")

    def export_with_dynamo(module, args, path, *, dynamo=True, **kwargs):
        fake_export(module, args, path, dynamo=dynamo, **kwargs)

    fake_torch = SimpleNamespace(
        float32="float32",
        no_grad=contextlib.nullcontext,
        nn=SimpleNamespace(Module=FakeModule),
        onnx=SimpleNamespace(export=export_with_dynamo),
    )
    loaders = {
        "AutoTokenizer": SimpleNamespace(from_pretrained=MagicMock(return_value=fake_tokenizer)),
        "AutoModel": SimpleNamespace(from_pretrained=MagicMock(return_value=fake_inner)),
        "AutoModelForSequenceClassification": SimpleNamespace(
            from_pretrained=MagicMock(return_value=fake_inner)
        ),
        "AutoModelForCausalLM": SimpleNamespace(
            from_pretrained=MagicMock(return_value=fake_inner)
        ),
    }
    fake_transformers = SimpleNamespace(**loaders)

    with patch.dict("sys.modules", {"torch": fake_torch, "transformers": fake_transformers}):
        result = export_to_onnx("mock/model", output_dir, task=task)

    assert result == output_dir
    assert (tmp_path / "exported" / "onnx" / "model.onnx").exists()
    loaders[loader_attr].from_pretrained.assert_called_once_with(
        "mock/model",
        torch_dtype="float32",
        low_cpu_mem_usage=True,
        device_map="cpu",
    )
    fake_tokenizer.save_pretrained.assert_called_once_with(output_dir)
    fake_inner.config.save_pretrained.assert_called_once_with(output_dir)
    if task == "causal-lm":
        assert fake_inner.config.use_cache is False


def test_export_requires_an_onnx_artifact(tmp_path):
    class FakeModule:
        def eval(self):
            return self

    fake_inner = MagicMock()
    fake_inner.config = SimpleNamespace(save_pretrained=MagicMock())
    fake_inner.eval.return_value = fake_inner
    fake_tokenizer = MagicMock(return_value={"input_ids": "ids", "attention_mask": "mask"})

    def noop_export(module, args, path, **kwargs):
        pass

    fake_torch = SimpleNamespace(
        float32="float32",
        no_grad=contextlib.nullcontext,
        nn=SimpleNamespace(Module=FakeModule),
        onnx=SimpleNamespace(export=noop_export),
    )
    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=MagicMock(return_value=fake_tokenizer)),
        AutoModel=SimpleNamespace(from_pretrained=MagicMock(return_value=fake_inner)),
    )

    with (
        patch.dict("sys.modules", {"torch": fake_torch, "transformers": fake_transformers}),
        pytest.raises(FileNotFoundError, match=r"model\.onnx"),
    ):
        export_to_onnx("mock/model", str(tmp_path / "exported"))


@pytest.mark.integration
@pytest.mark.skipif(not _HAS_EXPORT_DEPS, reason="requires torch and transformers")
def test_export_minilm_roundtrip(tmp_path):
    import onnxruntime as ort  # noqa: F401

    out = export_to_onnx("sentence-transformers/all-MiniLM-L6-v2", str(tmp_path))
    assert (tmp_path / "onnx" / "model.onnx").exists()
    assert out == str(tmp_path)
