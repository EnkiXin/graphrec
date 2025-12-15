#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh

# 1. 後台啟動 vLLM (使用專門的 vllm_env 環境)
conda activate vllm_env   # <--- 這裡必須是安裝了 vLLM 的新環境
nohup python -m vllm.entrypoints.openai.api_server \
  --model models/llm/Qwen2-0.5B-Instruct \
  --port 8000 \
  --gpu-memory-utilization 0.9 \
  --dtype half \
  --enforce-eager > vllm.log 2>&1 &
SERVER_PID=$!

# 2. 靜默等待服務器就緒
echo "等待服務器啟動中..."
while ! curl -s "http://127.0.0.1:8000/health" > /dev/null; do sleep 1; done
echo "服務器已就緒！"

# 3. 運行代碼 (切換回代碼專用的 llm4rec 環境)
conda activate llm4rec    # <--- 這裡是你降級了 OpenAI 的舊環境
export OPENAI_API_BASE="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="EMPTY"

python evaluate_qianwen.py \
  --backend openai \
  --model_name "models/llm/Qwen2-0.5B-Instruct" \
  --n_threads 500 \
  --max_tokens 50

# 4. 結束清理
kill $SERVER_PID
echo "任務結束，服務器已關閉。"