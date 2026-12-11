"""在混合语料样本上训练 16k BPE 分词器（tinyagent 从零组件之一）。

用法：
    ~/venv_fc/bin/python train_tokenizer.py \
        --inputs corpus/synth.txt corpus/stories.txt corpus/zhwiki.txt \
        --vocab 16384 --out tokenizer/tokenizer.json --sample-mb 300
语料大时用 --sample-mb 从每个文件随机抽字节段（按行对齐）训练，几分钟完成。
"""

import argparse
import random
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers


def sample_lines(path: str, max_bytes: int, rng: random.Random) -> list[str]:
    """随机起点按行对齐采样 max_bytes 字节。"""
    size = Path(path).stat().st_size
    if size <= max_bytes:
        return Path(path).read_text(encoding="utf-8").splitlines()
    chunks, taken = [], 0
    with open(path, encoding="utf-8", errors="ignore") as f:
        while taken < max_bytes:
            start = rng.randint(0, max(0, size - max_bytes))
            f.seek(start)
            f.readline()  # 对齐到行首
            got = 0
            while got < max_bytes // 4:  # 每个起点抽 1/4
                line = f.readline()
                if not line:
                    break
                chunks.append(line)
                got += len(line.encode("utf-8", "ignore"))
            taken += max_bytes // 4
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--out", default="tokenizer/tokenizer.json")
    ap.add_argument("--sample-mb", type=int, default=300, help="每文件采样 MB 数")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    corpus = []
    for p in args.inputs:
        if not Path(p).exists():
            print(f"[skip] {p} 不存在")
            continue
        lines = sample_lines(p, args.sample_mb * 1024 * 1024, rng)
        corpus.extend(lines)
        print(f"[load] {p}: {len(lines)} lines")
    print(f"[total] {len(corpus)} lines")

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab,
        special_tokens=["<|pad|>", "<|unk|>", "<|system|>", "<|user|>", "<|assistant|>",
                        "<|end|>", "<|tool_result|>", "<|beginning_of_text|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(corpus, trainer)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tok.save(args.out)
    print(f"[done] vocab={tok.get_vocab_size()} -> {args.out}")


if __name__ == "__main__":
    main()
