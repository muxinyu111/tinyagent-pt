"""TinyAgent 从零预训练器：memmap 数据 + bf16 + cosine LR + 断点续训。

用法：
    ~/venv_fc_train/bin/python train.py \
        --data corpus/all.bin --tokenizer tokenizer/tokenizer.json \
        --out ckpts --tokens 3_000_000_000 --seq-len 1024 --batch-size 32 \
        --accum 2 --lr 3e-4 --warmup 2000

数据格式：train.py --prep 阶段由 prep_corpus.py 产出 uint16 token 流（.bin），
训练时 memmap 按随机偏移切 [batch, seq+1] 窗口，input=x[:, :-1], target=x[:, 1:]。
"""

import argparse
import math
import os
import time

import numpy as np
import torch

from model import TinyAgentLM, TinyConfig


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="ckpts")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--tokens", type=float, default=3e9, help="总训练 token 数")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def main():
    args = get_args()
    device = "cuda"
    torch.manual_seed(1337)

    data = np.memmap(args.data, dtype=np.uint16, mode="r")
    n_tokens_data = len(data)
    print(f"[data] {n_tokens_data/1e6:.1f}M tokens in {args.data}")
    assert n_tokens_data > args.seq_len * 10, "语料太小"

    cfg = TinyConfig(max_seq_len=args.seq_len)
    model = TinyAgentLM(cfg).to(device)
    print(f"[model] {model.num_params()/1e6:.1f}M params")

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if (p.ndim == 1 or "embed" in name) else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

    total_steps = int(args.tokens / (args.batch_size * args.accum * args.seq_len))
    print(f"[plan] {total_steps} steps × {args.batch_size}×{args.accum}×{args.seq_len} tok")

    step0 = 0
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "last.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step0 = ck["step"] + 1
        print(f"[resume] from step {step0}")

    if args.compile:
        model = torch.compile(model)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        p = (step - args.warmup) / max(1, total_steps - args.warmup)
        p = min(1.0, p)
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio)
                          * 0.5 * (1 + math.cos(math.pi * p)))

    rng = np.random.default_rng(1337)
    model.train()
    t0 = time.time()
    losses = []
    for step in range(step0, total_steps):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            # 每个微 batch 随机起点（文档级shuffle在 prep 阶段做过，这里均匀采样）
            ix = rng.integers(0, n_tokens_data - args.seq_len - 1, size=args.batch_size)
            buf = np.stack([data[i:i + args.seq_len + 1].astype(np.int64) for i in ix])
            x = torch.from_numpy(buf[:, :-1]).to(device, non_blocking=True)
            y = torch.from_numpy(buf[:, 1:]).to(device, non_blocking=True)
            # bf16 混合精度：fp32 master 权重 + autocast 前向（3080 Ti tensor core 加速）
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            (loss / args.accum).backward()
            losses.append(loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % args.log_every == 0:
            spd = (time.time() - t0) / args.log_every
            done = (step + 1 - step0)
            eta_h = spd * (total_steps - step - 1) / 3600
            print(f"[step {step+1}/{total_steps}] loss={np.mean(losses[-args.log_every*args.accum:]):.4f} "
                  f"lr={lr:.2e} {spd:.2f}s/it ETA={eta_h:.1f}h", flush=True)
            losses = []
            t0 = time.time()
        if (step + 1) % args.save_every == 0 or (step + 1) == total_steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "step": step, "cfg": cfg.__dict__,
                        "tokens_done": (step + 1) * args.batch_size * args.accum * args.seq_len},
                       ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
            print(f"[ckpt] saved at step {step+1}", flush=True)

    # 最终模型单独存一份干净权重（给推理/评测用）
    sd = model.state_dict()
    torch.save({"model": {k: v.cpu() for k, v in sd.items()}, "cfg": cfg.__dict__,
                "step": total_steps - 1}, os.path.join(args.out, "final.pt"))
    print("[done] final.pt saved")


if __name__ == "__main__":
    main()
