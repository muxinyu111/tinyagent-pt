"""LoRA adapter 合并回基座（新机重建合并模型用，替代迁移 3.1G 权重）。

用法：
    python3 merge_adapter.py <base_model_dir> <adapter_dir> <out_dir>
"""

import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_dir, adapter_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
print(f"[merge] base={base_dir} adapter={adapter_dir} -> {out_dir}")
model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, adapter_dir)
model = model.merge_and_unload()
model.save_pretrained(out_dir)
tok = AutoTokenizer.from_pretrained(base_dir)
tok.save_pretrained(out_dir)
print("[merge] done")
