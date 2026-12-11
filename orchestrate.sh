#!/usr/bin/env bash
# TinyAgent 新机总指挥：慢链路小件 + 快车道语料重建 + 合并 + 点火训练 + 训完自动关机
# 一次 nohup 全自动；产物与标记见 /root/migrate/orchestrate.log
set -e
export HF_ENDPOINT=https://hf-mirror.com
M="-i https://pypi.tuna.tsinghua.edu.cn/simple"
cd /root/tinyagent-pt
mkdir -p corpus tokenizer ckpts logs fc-ft-adapter fc-base models/qwen2.5-1.5b-fc-merged slowlink

echo "[O0] 慢链路小件（adapter+tokenizer+holdout+RESULTS，~77M@0.24MB/s≈6min）后台开跑"
(
  scp -q -P 22 ubuntu@OLD_HOST_PLACEHOLDER:~/fc-ft/saves/qwen2.5-1.5b-fc/lora-sft/adapter_model.safetensors fc-ft-adapter/ &&
  scp -q -P 22 ubuntu@OLD_HOST_PLACEHOLDER:~/fc-ft/saves/qwen2.5-1.5b-fc/lora-sft/adapter_config.json fc-ft-adapter/ &&
  scp -q -P 22 ubuntu@OLD_HOST_PLACEHOLDER:~/tinyagent-pt/tokenizer/tokenizer.json tokenizer/ &&
  scp -q -P 22 ubuntu@OLD_HOST_PLACEHOLDER:~/tinyagent-pt/corpus/holdout.txt corpus/ &&
  scp -q -P 22 ubuntu@OLD_HOST_PLACEHOLDER:~/fc-ft/logs/RESULTS.md logs/
  echo SLOWLINK_DONE
) > logs/slowlink.log 2>&1 &

echo "[O2] 快车道：语料下载（ModelScope CDN ~34MB/s）"
cp /tmp/xlam_test.json corpus/xlam_raw.json
curl -sL --max-time 600 -o corpus/stories_raw.txt \
  "https://modelscope.cn/datasets/AI-ModelScope/TinyStories/resolve/master/TinyStoriesV2-GPT4-train.txt"
python3 - <<PYEOF
import json, urllib.request
u = "https://modelscope.cn/api/v1/datasets/AiNiklaus/wikipedia-zh-cn-20250320/repo/tree?Revision=master&Recursive=true"
files = json.load(urllib.request.urlopen(u, timeout=30))["Data"]["Files"]
pqs = [f["Path"] for f in files if f["Path"].endswith(".parquet")]
print("parquets:", pqs[:4])
for p in pqs[:2]:
    out = "corpus/" + p.replace("/", "_")
    urllib.request.urlretrieve(
        f"https://modelscope.cn/datasets/AiNiklaus/wikipedia-zh-cn-20250320/resolve/master/{p}", out)
    print("got", out)
PYEOF
python3 - <<PYEOF
import pandas as pd, glob
with open("corpus/zhwiki.txt", "w", encoding="utf-8") as out:
    for pq in sorted(glob.glob("corpus/2023110*.parquet") + glob.glob("corpus/*wikipedia*.parquet") + glob.glob("corpus/train*.parquet")):
        try:
            df = pd.read_parquet(pq, columns=["text"])
        except Exception:
            continue
        for t in df["text"]:
            out.write(t.replace("\n", " ") + "\n")
        print("extracted:", pq, len(df))
PYEOF
python3 - <<PYEOF
# TinyStories 原始文件即纯文本，直接改名为 stories.txt
import os, shutil
shutil.move("corpus/stories_raw.txt", "corpus/stories.txt")
print("stories ready:", os.path.getsize("corpus/stories.txt")//2**20, "MB")
PYEOF

echo "[O3] 合成语料 400k 对话（CPU ~15-20 分钟）"
python3 scripts/gen_synth.py --xlam corpus/xlam_raw.json --out corpus/synth.txt --n-dialogs 400000 --seed 7

echo "[O3b] 等慢链路小件到位"
for i in $(seq 1 60); do
  grep -q SLOWLINK_DONE logs/slowlink.log 2>/dev/null && break
  sleep 30
done
ls -la fc-ft-adapter/ tokenizer/ | head -8

echo "[O4] 流式打包 token 流"
python3 scripts/prep_corpus.py \
  --inputs corpus/synth.txt corpus/stories.txt corpus/zhwiki.txt \
  --tokenizer tokenizer/tokenizer.json --out corpus/train.bin --holdout-ratio 0.005

echo "[O5] 重建合并模型（基座 modelscope 秒下 + peft 合并）"
python3 -m pip install -q $M peft modelscope pandas pyarrow
modelscope download --model Qwen/Qwen2.5-1.5B-Instruct --local_dir fc-base
python3 scripts/merge_adapter.py fc-base fc-ft-adapter models/qwen2.5-1.5b-fc-merged

echo "[O6] 点火预训练（4090 · batch64×1024 · ~21k 步）"
nohup python3 scripts/train.py --data corpus/train.bin \
  --out ckpts --seq-len 1024 --batch-size 64 --accum 1 --lr 3e-4 \
  --tokens 1.4e9 --warmup 2000 --save-every 5000 --log-every 50 --compile \
  > logs/pretrain.log 2>&1 &
TRAIN_PID=$!
echo "train pid $TRAIN_PID"
sleep 420
grep -E "step|loss" logs/pretrain.log | tail -3 || true

echo "[O7] 等训练完成（~4-7h），期间脚本保持存活"
while ! grep -q "\[done\] final.pt saved" logs/pretrain.log 2>/dev/null; do
  if ! ps -p $TRAIN_PID >/dev/null 2>&1; then
    echo "TRAIN_PROCESS_DIED"; tail -15 logs/pretrain.log; exit 3
  fi
  sleep 600
done
echo TRAIN_COMPLETE
rm -rf corpus/synth.txt corpus/stories.txt corpus/zhwiki.txt corpus/xlam_raw.json fc-base
sync
sleep 20
shutdown now
