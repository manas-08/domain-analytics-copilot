# Model shortlist

The first training candidate was **Qwen2.5-Coder-0.5B-Instruct**. That choice was about fitting a CPU-only machine with 16 GB of RAM. It was not a claim that this model is the most accurate.

| Model | Role in this project | Status in this repo |
| --- | --- | --- |
| Qwen/Qwen2.5-Coder-0.5B-Instruct | First LoRA base model | Scored. Best domain-only 0.5B execution accuracy on the original four questions is 0.75. |
| Qwen/Qwen2.5-Coder-1.5B-Instruct | Larger coder from the same family | Scored and served. Best path is `adapters/qwen2.5-coder-1.5b-lora-contrast-v2` plus rules: execution accuracy 1.0 on the original four and on the 18-question set. |
| deepseek-ai/deepseek-coder-1.3b-instruct | Alternate compact coder | Scored base-only (no LoRA) with the same rules path: execution accuracy 0.0 on the original four, 0.22 on the 18-question set. Not trained. Confirm the model-card license before training or redistribution. |
| defog/sqlcoder-7b-2 | Specialist reference | Not run. 7B is too large for the 16 GB CPU baseline. Quantized inference is optional and not wired up. |

Selection criteria used here:

- Execution accuracy on held-out questions
- SQL that parses
- Tables and columns that exist in the supplied schema
- Inference latency
- Memory during inference
- License and local deployment

Confirm each license on the Hugging Face model card before publishing weights. Parameter count alone will not decide the base model.

QLoRA and bitsandbytes are out of the first experiment. They need a CUDA GPU. The training script uses float32 LoRA so it can run on CPU, with optional disk offload for the 1.5B model.
