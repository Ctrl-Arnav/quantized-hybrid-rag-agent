import json
import re
import time
from typing import Literal

import torch
from pydantic import ValidationError
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.schemas import AgentAction, RetrievedDoc

SYSTEM_PROMPT = """You are a precise technical RAG assistant.
Answer ONLY using the provided context documents. If the query asks for arithmetic, use the `calculator` tool.
If the context does NOT contain enough information to answer, you MUST choose `insufficient_context`.

Output ONLY a single raw JSON object matching this exact schema (no markdown fences, no prose):
{
  "thought": "short reasoning grounded in context",
  "tool_name": "answer_from_context" | "calculator" | "insufficient_context",
  "tool_args": {"answer": "..."} OR {"expression": "1/(60+1)"} OR {"reason": "..."},
  "citations": ["DOC-101"],
  "confidence": 0.9
}"""


def _extract_json(text: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    return match.group(0) if match else cleaned


class LocalQuantizedAgent:
    """Open-weight SLM agent supporting FP16, INT8, and 4-bit NF4 quantization."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-3B-Instruct",
        precision: Literal["fp16", "int8", "nf4"] = "nf4",
        max_new_tokens: int = 220,
    ):
        self.model_id = model_id
        self.precision = precision
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = self._load_model(model_id, precision)

    @staticmethod
    def _load_model(model_id: str, precision: str):
        if precision == "fp16":
            return AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.float16, device_map="auto"
            )
        if precision == "int8":
            cfg = BitsAndBytesConfig(load_in_8bit=True)
            return AutoModelForCausalLM.from_pretrained(
                model_id, quantization_config=cfg, device_map="auto"
            )
        if precision == "nf4":
            cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            return AutoModelForCausalLM.from_pretrained(
                model_id, quantization_config=cfg, device_map="auto"
            )
        raise ValueError(f"Unsupported precision mode: {precision}")

    def _generate(self, messages: list[dict]) -> tuple[str, float, float]:
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        dt = time.perf_counter() - t0
        gen_tokens = out[0][inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        tps = len(gen_tokens) / max(dt, 1e-6)
        return text, dt, tps

    def run(
        self, query: str, docs: list[RetrievedDoc], max_retries: int = 1
    ) -> tuple[AgentAction, float, float, int]:
        context_block = "\n".join([f"[{d.id}] ({d.title}) {d.text}" for d in docs])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context_block}\n\nQuery: {query}"},
        ]

        total_dt = 0.0
        last_tps = 0.0
        last_error = ""

        for attempt in range(max_retries + 1):
            raw_text, dt, tps = self._generate(messages)
            total_dt += dt
            last_tps = tps
            candidate = _extract_json(raw_text)
            try:
                action = AgentAction.model_validate_json(candidate)
                return action, total_dt, last_tps, attempt
            except (ValidationError, json.JSONDecodeError) as exc:
                last_error = str(exc)
                messages.append({"role": "assistant", "content": raw_text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your output failed JSON schema validation: {last_error}. "
                            "Return ONLY a valid raw JSON object matching the schema."
                        ),
                    }
                )

        fallback = AgentAction(
            thought=f"Fallback triggered after schema validation failure: {last_error[:120]}",
            tool_name="insufficient_context",
            tool_args={"reason": "Model failed to emit a schema-valid JSON action."},
            citations=[],
            confidence=0.0,
        )
        return fallback, total_dt, last_tps, max_retries
