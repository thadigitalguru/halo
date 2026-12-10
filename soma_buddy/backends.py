"""Token generators. Both take prompts already rendered by soma_buddy.prompts and return raw continuations decoded
with special tokens kept, so prompt rendering and answer extraction stay outside them.
"""

import gc
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText


def merge_adapter(model, adapter: str, revision: str | None = None):
    """The model with a trained PEFT adapter merged in; raises when no trained LoRA weight attached, which is what a
    key-name mismatch between the adapter and this model class leaves (PEFT only warns about it)."""
    peft_model = PeftModel.from_pretrained(model, adapter, revision=revision)
    trained = sum(1 for name, weight in peft_model.named_parameters() if "lora_B" in name and weight.abs().sum() > 0)
    if not trained:
        raise ValueError(f"adapter {adapter!r} attached no trained LoRA weight to {type(model).__name__}; its module "
                         "names do not match this model class")  # fmt: skip
    return peft_model.merge_and_unload()


class TransformersBackend:
    """In-process generation on one GPU: the backend eval_command uses, since the judges rerun in Halo's image."""

    def __init__(
        self,
        model_id: str,
        revision: str,
        batch_size: int,
        adapter: str | None = None,
        adapter_revision: str | None = None,
    ):
        config = AutoConfig.from_pretrained(model_id, revision=revision)
        # A composite (Gemma 4, Qwen3.5) generates text through its conditional class.
        model_class = AutoModelForImageTextToText if hasattr(config, "text_config") else AutoModelForCausalLM
        self.model = model_class.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16, device_map="cuda")
        if adapter:
            self.model = merge_adapter(self.model, adapter, adapter_revision)
        self.model.eval()
        self.batch_size = batch_size

    def close(self) -> None:
        """Free the model's GPU memory, so the next model loads onto an empty card."""
        del self.model
        gc.collect()
        torch.cuda.empty_cache()

    def generate(self, tokenizer, prompts: list[str], stop: list[str], max_tokens: int, temperature: float, seed: int):
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        stop_ids = [_single_token_id(tokenizer, marker) for marker in stop]
        torch.manual_seed(seed)
        outputs = []
        for start in range(0, len(prompts), self.batch_size):
            batch = tokenizer(
                prompts[start : start + self.batch_size], return_tensors="pt", padding=True, add_special_tokens=False
            ).to(self.model.device)
            sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
            with torch.inference_mode():
                ids = self.model.generate(
                    **batch,
                    max_new_tokens=max_tokens,
                    eos_token_id=stop_ids,
                    pad_token_id=tokenizer.pad_token_id,
                    top_p=1.0,
                    top_k=0,
                    repetition_penalty=1.0,
                    **sampling,  # 0 and 1.0 switch both off
                )
            new = ids[:, batch["input_ids"].shape[1] :]
            outputs.extend(tokenizer.batch_decode(new, skip_special_tokens=False))
        return outputs


class CompletionsBackend:
    """A vLLM server's /v1/completions, fed the same rendered prompt; for our own fast runs."""

    def __init__(self, endpoint: str, model_id: str, concurrency: int):
        self.endpoint, self.model_id, self.concurrency = endpoint.rstrip("/"), model_id, concurrency

    def generate(self, tokenizer, prompts: list[str], stop: list[str], max_tokens: int, temperature: float, seed: int):
        def one(index_prompt):
            index, prompt = index_prompt
            body = {
                "model": self.model_id,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": 1.0,
                "top_k": -1,
                "repetition_penalty": 1.0,
                "seed": seed * 100_003 + index,
                "stop": stop,
                "include_stop_str_in_output": True,
                "skip_special_tokens": False,
                # The rendered prompt already holds the template's BOS; a second one would change the prompt.
                "add_special_tokens": False,
            }
            request = urllib.request.Request(
                f"{self.endpoint}/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.load(response)["choices"][0]["text"]

        with ThreadPoolExecutor(self.concurrency) as pool:
            return list(pool.map(one, enumerate(prompts)))

    def close(self) -> None:
        """Nothing to free: the server owns the model."""


def _single_token_id(tokenizer, marker: str) -> int:
    ids = tokenizer.convert_tokens_to_ids([marker])
    if ids[0] is None or ids[0] == tokenizer.unk_token_id:
        raise ValueError(f"stop marker {marker!r} is not one token of this tokenizer; fix prompting.per_family.stop")
    return ids[0]
