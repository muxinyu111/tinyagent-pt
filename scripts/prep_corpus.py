"""语料预处理（流式版）：文本 -> uint16 token 流 .bin，分块编码防止 RAM 爆炸。

关键设计：逐块（CHUNK 行）编码并即时追加写盘，全程不持有全量 token 列表
（2.5B token 的 python list ≈ 70G 内存，单次 encode 会打爆 62G 机器）。

用法：
    ~/venv_fc/bin/python prep_corpus.py \
        --inputs corpus/synth.txt corpus/stories.txt corpus/zhwiki.txt \
        --tokenizer tokenizer/tokenizer.json --out corpus/train.bin \
        --holdout-ratio 0.005
"""

import argparse
import random
from pathlib import Path

import numpy as np
from transformers import PreTrainedTokenizerFast

CHUNK_LINES = 20000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--out", default="corpus/train.bin")
    ap.add_argument("--holdout-out", default="corpus/holdout.txt")
    ap.add_argument("--holdout-ratio", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    # 纯 tokenizers 库训出的 BPE：用精确类加载（AutoTokenizer 对裸目录会去猜 model_type 而失败）
    tok = PreTrainedTokenizerFast(tokenizer_file=args.tokenizer)
    rng = random.Random(args.seed)

    total_tokens = 0
    hold_fh = open(args.holdout_out, "w", encoding="utf-8")
    with open(args.out, "wb") as out:
        for p in args.inputs:
            path = Path(p)
            if not path.exists():
                print(f"[skip] {p}")
                continue
            n_in_src = 0
            buf_lines = []
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if rng.random() < args.holdout_ratio:
                        hold_fh.write(line)
                        continue
                    buf_lines.append(line)
                    n_in_src += 1
                    if len(buf_lines) >= CHUNK_LINES:
                        total_tokens += _encode_chunk(tok, buf_lines, out)
                        buf_lines = []
            if buf_lines:
                total_tokens += _encode_chunk(tok, buf_lines, out)
            print(f"[src] {p}: kept={n_in_src}", flush=True)
    hold_fh.close()

    print(f"[done] {total_tokens/1e6:.1f}M tokens -> {args.out} "
          f"({Path(args.out).stat().st_size/1e9:.2f} GB)")


def _encode_chunk(tok, lines: list[str], out) -> int:
    ids = tok(lines, add_special_tokens=False)["input_ids"]  # 批量编码，并行
    chunk = np.fromiter((i for row in ids for i in row), dtype=np.uint16)
    assert chunk.max(initial=0) < 65536
    out.write(chunk.tobytes())
    return len(chunk)


if __name__ == "__main__":
    main()
