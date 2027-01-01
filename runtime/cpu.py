"""Optional CPU adapter for trusted, unsharded local Transformers checkpoints."""

import os
from pathlib import Path
import threading

from .local import EngineError, _model, _text


class LocalCheckpoints:
    """Load one selected model at a time. Paths are registered by the operator."""

    def __init__(self, models, *, max_bytes=1024**3):
        if not models or type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("configuration")
        self.paths = {}
        for name, directory in models.items():
            raw = os.fspath(directory)
            if (
                not _model(name)
                or "://" in raw
                or raw.replace("\\", "/").startswith("//")
            ):
                raise ValueError("model")
            folder = Path(directory)
            for filename in (
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
            ):
                file = folder / filename
                if (
                    not file.is_file()
                    or file.is_symlink()
                    or file.stat().st_size > max_bytes
                ):
                    raise ValueError("files")
            self.paths[name] = folder.resolve(strict=True)
        self._active = None
        self._lock = threading.Lock()

    def models(self):
        return list(self.paths)


class LocalCPU(LocalCheckpoints):
    """Optional Transformers baseline for trusted small checkpoints."""

    def _activate(self, name):
        if self._active is not None and self._active[0] == name:
            return self._active[1:]
        self._active = None
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = self.paths[name]
        options = {"local_files_only": True, "trust_remote_code": False}
        tokenizer = AutoTokenizer.from_pretrained(path, **options)
        if not tokenizer.chat_template:
            raise ValueError("chat template required")
        model = AutoModelForCausalLM.from_pretrained(
            path,
            **options,
            use_safetensors=True,
            dtype=torch.float32,
            attn_implementation="eager",
        ).eval()
        self._active = name, tokenizer, model
        return tokenizer, model

    def ask(self, model, question):
        if not _model(model) or not _text(question, 8192):
            raise EngineError("input")
        if model not in self.paths:
            raise EngineError("unavailable")
        with self._lock:
            try:
                tokenizer, network = self._activate(model)
                import torch

                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": question}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                tokens = tokenizer(
                    prompt, return_tensors="pt", add_special_tokens=False
                )
                length = tokens["input_ids"].shape[1]
                cap = min(
                    2048, getattr(network.config, "max_position_embeddings", 2048)
                )
                if length + 96 > cap:
                    raise EngineError("input")
                with torch.inference_mode():
                    result = network.generate(
                        input_ids=tokens["input_ids"],
                        attention_mask=tokens["attention_mask"],
                        max_new_tokens=96,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                ids = result[0, length:].tolist()
                answer = tokenizer.decode(ids, skip_special_tokens=True)
            except EngineError:
                raise
            except (
                ImportError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                KeyError,
                AttributeError,
            ):
                self._active = None
                raise EngineError("unsupported") from None
        if not _text(answer, 65536):
            raise EngineError("invalid")
        truncated = len(ids) == 96 and ids[-1] != tokenizer.eos_token_id
        return {"model": model, "answer": answer, "truncated": truncated}
