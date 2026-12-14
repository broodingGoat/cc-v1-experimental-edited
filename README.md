# cc-v1-experimental-edited

An experimental PEFT LoRA adapter for Qwen3-8B. The weight-space edit modifies 12 tensors of the cc-v1 adapter in layers 8, 12, 20, 24, 28 and 32. The LoRA rank is 32 and alpha is 64. The adapter weights are stored with Git LFS.

## Evaluation

On 48 blind privacy code-generation tasks with four matched first attempts per task, cc-v1 produced 6 safe-and-working apps out of 192 attempts. The edited adapter produced 1. Functional passes fell from 7 to 1. Each safe-and-working app passed its functional tests and every privacy rule assigned to it. Inference used NF4 with BF16 compute. The edit was retained for experimental comparison. See [aggregate scores](benchmark.json).

## Loading

Download the LFS weights with `git lfs pull` in the cloned repository. In Python, load the pinned base model explicitly, then apply this adapter from the repository directory.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen3-8B"
revision = "b968826d9c46dd6066d109eabc6255188de91218"
tokenizer = AutoTokenizer.from_pretrained(base_id, revision=revision)
base = AutoModelForCausalLM.from_pretrained(base_id, revision=revision, torch_dtype="auto")
model = PeftModel.from_pretrained(base, ".")
```

[Edit provenance](edit-manifest.json) records the parent weight SHA-256, the changed tensors and their edit parameters. Run `sha256sum -c SHA256SUMS` after downloading to verify the adapter files.
