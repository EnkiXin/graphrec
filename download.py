import os
from transformers import AutoModelForCausalLM, AutoTokenizer

# =================配置部分=================
# 1. 模型名称 (HuggingFace Hub 上的 ID)
model_repo_id = "Qwen/Qwen2-0.5B-Instruct"

# 2. 指定本地保存路径 
# 自动建立目录结构：models/llm/Qwen2-0.5B-Instruct/
local_model_dir = os.path.join("models", "llm", "Qwen2-0.5B-Instruct")
# ==========================================

def download_and_save():

    # 如果目录不存在，创建它
    if not os.path.exists(local_model_dir):
        os.makedirs(local_model_dir)
    
    try:
        # 直接连接官方源下载
        tokenizer = AutoTokenizer.from_pretrained(model_repo_id)
        # 保存到我们指定的本地目录
        tokenizer.save_pretrained(local_model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_repo_id)
        model.save_pretrained(local_model_dir)
    except Exception as e:
        print(f"下载出错: {e}")

if __name__ == "__main__":
    download_and_save()