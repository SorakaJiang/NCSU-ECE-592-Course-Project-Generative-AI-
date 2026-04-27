"""Generator wrapper for answer production from retrieved evidence."""
from __future__ import annotations

from typing import Dict, List, Optional


class Generator:
    def __init__(
        self,
        model_name: str = "microsoft/Phi-3-mini-4k-instruct",
        cache_dir: Optional[str] = None,
        max_input_tokens: int = 2048,
    ):
        from .cache import configure_model_cache

        configure_model_cache()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_input_tokens = max_input_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _input_device(self):
        device = getattr(self.model, "device", None)
        if device is not None:
            return device
        return next(self.model.parameters()).device

    def generate_answer(
        self,
        question: str,
        passages: List[Dict],
        max_new_tokens: int = 100,
        temperature: float = 0.0,
    ) -> str:
        context = self._format_context(passages)
        prompt = self._build_prompt(question, context)
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )
        inputs = {k: v.to(self._input_device()) for k, v in inputs.items()}

        generate_kwargs = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature > 0:
            generate_kwargs["temperature"] = temperature

        with self.torch.inference_mode():
            outputs = self.model.generate(**generate_kwargs)

        generated = outputs[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def _format_context(self, passages: List[Dict]) -> str:
        if not passages:
            return "No documents were retrieved."

        context_parts = []
        for i, passage in enumerate(passages, start=1):
            title = passage.get("title", "")
            text = passage.get("text") or passage.get("content") or ""
            if title:
                context_parts.append(f"[Document {i}] {title}: {text}")
            else:
                context_parts.append(f"[Document {i}] {text}")
        return "\n".join(context_parts)

    def _build_prompt(self, question: str, context: str) -> str:
        system = (
            "You are a helpful assistant. Answer the question based only on the provided "
            "documents. Be concise and factual. If the documents do not contain the answer, "
            "say 'I don't know'."
        )
        user = f"Documents:\n{context}\n\nQuestion: {question}\nAnswer:"

        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass

        return f"{system}\n\n{user}\n"

    def generate_abstention(self) -> str:
        return "I don't know."
