"""merge_adapter: a trained adapter merges at the requested revision, and one that attaches no trained weight is
refused."""

import pytest

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

import torch  # noqa: E402

from soma_buddy.backends import merge_adapter  # noqa: E402


def _tiny():
    config = transformers.LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                      num_attention_heads=2, num_key_value_heads=2)  # fmt: skip
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(config)


def _save_adapter(path, trained: bool) -> None:
    model = peft.get_peft_model(_tiny(), peft.LoraConfig(r=2, target_modules=["q_proj"]))
    if trained:
        for name, weight in model.named_parameters():
            if "lora_B" in name:
                torch.nn.init.ones_(weight)
    model.save_pretrained(path)


def test_a_trained_adapter_changes_the_merged_weights(tmp_path):
    _save_adapter(tmp_path, trained=True)
    base = _tiny()
    before = base.model.layers[0].self_attn.q_proj.weight.clone()
    merged = merge_adapter(base, str(tmp_path))
    assert not torch.equal(merged.model.layers[0].self_attn.q_proj.weight, before)


def test_an_adapter_with_no_trained_weight_is_refused(tmp_path):
    _save_adapter(tmp_path, trained=False)
    with pytest.raises(ValueError, match="no trained LoRA weight"):
        merge_adapter(_tiny(), str(tmp_path))


def test_the_adapter_revision_reaches_the_hub_download(tmp_path, monkeypatch):
    _save_adapter(tmp_path, trained=True)
    seen = {}
    load = peft.PeftModel.from_pretrained

    def recording(model, adapter, **kwargs):
        seen.update(kwargs)
        return load(model, adapter)

    monkeypatch.setattr(peft.PeftModel, "from_pretrained", recording)
    merge_adapter(_tiny(), str(tmp_path), "06ac1c8387be2cb7132c770775da6721de48cf10")
    assert seen["revision"] == "06ac1c8387be2cb7132c770775da6721de48cf10"
