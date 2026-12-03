"""Local Hugging Face text-to-SQL generator.

Weights are loaded on the first call. The default model is small enough to
be the CPU baseline; a saved LoRA directory can be passed as ``adapter_path``.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from analytics_copilot.generation.fewshot import FewShotExample
from analytics_copilot.generation.prompt import (
    GenerationError,
    extract_sql,
    render_model_prompt,
    render_repair_model_prompt,
)
from analytics_copilot.generation.rules import apply_generation_rules


class HuggingFaceSqlGenerator:
    """Generate SQL with a causal language model and an optional LoRA adapter."""

    def __init__(
        self,
        model_name: str,
        adapter_path: str | None = None,
        offload_dir: str | None = None,
        cpu_memory_limit: str = "3GiB",
        torch_dtype: str = "float32",
    ) -> None:
        self.model_name = model_name
        self.adapter_path = adapter_path
        self.offload_dir = offload_dir
        self.cpu_memory_limit = cpu_memory_limit
        self.torch_dtype = torch_dtype
        self._model = None
        self._tokenizer = None

    def generate(
        self,
        question: str,
        schema_ddl: str,
        parameters: Mapping[str, object] | None = None,
        examples: Sequence[FewShotExample] | None = None,
    ) -> str:
        """Return one SQL statement for ``question``.

        Args:
            question: Natural-language question.
            schema_ddl: Retrieved schema text.
            parameters: Named bind values to show in the prompt.
            examples: Optional verified question/SQL pairs for few-shot context.

        Raises:
            GenerationError: The model library is missing, weights cannot load,
                or the completion does not contain SQL.
        """
        try:
            _, tokenizer = self._load()
            text = self._complete(
                render_model_prompt(
                    tokenizer,
                    question,
                    schema_ddl,
                    parameters,
                    examples,
                )
            )
        except GenerationError:
            raise
        except Exception as exc:
            raise GenerationError(f"{exc.__class__.__name__}: {exc}") from exc
        sql = extract_sql(text)
        if not sql:
            raise GenerationError("The model response did not contain a SQL statement.")
        return apply_generation_rules(sql, question, parameters)

    def repair(
        self,
        question: str,
        schema_ddl: str,
        *,
        failed_sql: str,
        errors: tuple[str, ...] | list[str],
        parameters: Mapping[str, object] | None = None,
        examples: Sequence[FewShotExample] | None = None,
    ) -> str:
        """Return one corrected SQL statement after a failed attempt."""
        try:
            _, tokenizer = self._load()
            text = self._complete(
                render_repair_model_prompt(
                    tokenizer,
                    question,
                    schema_ddl,
                    failed_sql=failed_sql,
                    errors=errors,
                    parameters=parameters,
                    examples=examples,
                )
            )
        except GenerationError:
            raise
        except Exception as exc:
            raise GenerationError(f"{exc.__class__.__name__}: {exc}") from exc
        sql = extract_sql(text)
        if not sql:
            raise GenerationError("The repair response did not contain a SQL statement.")
        return apply_generation_rules(sql, question, parameters)

    def _complete(self, prompt: str) -> str:
        try:
            model, tokenizer = self._load()
            import torch

            inputs = tokenizer(prompt, return_tensors="pt")
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            new_tokens = output[0, inputs["input_ids"].shape[-1] :]
            return tokenizer.decode(new_tokens, skip_special_tokens=True)
        except GenerationError:
            raise
        except Exception as exc:
            raise GenerationError(f"{exc.__class__.__name__}: {exc}") from exc

    def _load(self):
        if self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise GenerationError(
                "Model dependencies are not installed. Install the ml extra."
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        if self.torch_dtype not in dtype_map:
            raise GenerationError(
                f"Unsupported torch_dtype {self.torch_dtype!r}. "
                "Use float32, float16, or bfloat16."
            )
        load_kwargs: dict[str, object] = {
            "torch_dtype": dtype_map[self.torch_dtype],
            "low_cpu_mem_usage": True,
        }
        if self.offload_dir:
            Path(self.offload_dir).mkdir(parents=True, exist_ok=True)
            load_kwargs.update(
                device_map="cpu",
                offload_folder=self.offload_dir,
                max_memory={"cpu": self.cpu_memory_limit},
            )
        model = AutoModelForCausalLM.from_pretrained(self.model_name, **load_kwargs)
        if self.adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter_path)
        model.eval()
        self._tokenizer = tokenizer
        self._model = model
        return model, tokenizer
