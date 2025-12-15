import pickle
import numpy as np

# 讀取剛剛生成的結果文件
file_path = 'results/test_with_reflect_and_rerank.pkl'

print(f"📖 正在讀取文件: {file_path} ...")

try:
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    
    print("\n✅ 讀取成功！")
    print(f"數據類型: {type(data)}")
    
    # 假設 data 是一個列表或字典，我們看看前幾條
    if isinstance(data, list):
        print(f"總共有 {len(data)} 條記錄")
        print("-" * 30)
        for i in range(min(5, len(data))):
            print(f"第 {i+1} 條數據: {data[i]}")
            print("-" * 30)
    elif isinstance(data, dict):
        print(f"包含的鍵 (Keys): {data.keys()}")
        # 如果有預測結果，嘗試打印一些
        for key in data:
            print(f"\n查看 '{key}' 的前 2 條數據:")
            print(data[key][:2] if isinstance(data[key], list) else data[key])
            
except Exception as e:
    print(f"\n❌ 讀取失敗: {e}")

