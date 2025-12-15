#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh

# 1. 後台啟動 vLLM (換成 7B 模型！)
conda activate vllm_env
nohup python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-7B-Instruct \
  --port 8000 \
  --gpu-memory-utilization 0.9 \
  --dtype half \
  --enforce-eager > vllm.log 2>&1 &
SERVER_PID=$!

# 2. 靜默等待服務器就緒 (7B 加載會稍微慢一點點，約 10-20 秒)
while ! curl -s "http://127.0.0.1:8000/health" > /dev/null; do sleep 1; done
echo "服務器已就緒！"

# 3. 運行代碼
conda activate llm4rec
export OPENAI_API_BASE="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="EMPTY"

# 為了防止 7B 輸出過長，可以適當把 max_tokens 調大一點點，比如 50
python evaluate_qianwen.py \
  --backend openai \
  --model_name "Qwen/Qwen2.5-7B-Instruct" \
  --n_threads 500 \
  --max_tokens 1024

# 4. 結束清理
kill $SERVER_PID
echo "任務結束。"