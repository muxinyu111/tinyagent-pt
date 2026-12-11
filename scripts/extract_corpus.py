"""把下载的 parquet 语料提取为纯文本，并按配额裁剪（磁盘受限环境设计）。

- zhwiki parquet: 列 text，逐分片提取后立刻删除缓存源文件（回收磁盘）
- TinyStories: 单文件，取前 --stories-lines 行（约 130 万个故事 ≈ 0.9B token 的一半规模）

用法：
    ~/venv_fc/bin/python extract_corpus.py \
        --parquets <p1.parquet> <p2.parquet> --zh-out corpus/zhwiki.txt \
        --stories-src <TinyStoriesV2-GPT4-train.txt> --stories-out corpus/stories.txt \
        --stories-lines 1300000
"""

import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquets", nargs="*", default=[])
    ap.add_argument("--zh-out", default="corpus/zhwiki.txt")
    ap.add_argument("--stories-src", default="")
    ap.add_argument("--stories-out", default="corpus/stories.txt")
    ap.add_argument("--stories-lines", type=int, default=1300000)
    args = ap.parse_args()

    if args.parquets:
        import pandas as pd
        with open(args.zh_out, "w", encoding="utf-8") as out:
            for pq in args.parquets:
                df = pd.read_parquet(pq, columns=["text"])
                for t in df["text"]:
                    out.write(t.replace("\n", " ") + "\n")
                print(f"[zh] {pq}: {len(df)} articles", flush=True)
                # 源文件删掉回收磁盘（缓存里的 parquet，提取完即弃）
                src = Path(pq)
                if src.exists() and "huggingface" in str(src):
                    src.unlink()
                    try:
                        src.parent.rmdir()
                    except OSError:
                        pass

    if args.stories_src:
        src = Path(args.stories_src)
        if not src.exists():
            print(f"[skip] {src} 不存在")
        else:
            n = 0
            with open(src, encoding="utf-8", errors="ignore") as f, \
                 open(args.stories_out, "w", encoding="utf-8") as out:
                for line in f:
                    out.write(line)
                    n += 1
                    if n >= args.stories_lines:
                        break
            print(f"[stories] wrote {n} lines -> {args.stories_out}", flush=True)


if __name__ == "__main__":
    main()
