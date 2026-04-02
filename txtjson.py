import json
import re

def txt_to_json(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        content = f.read()

    # 分割条目
    entries = content.split('--------------------------------------------------')
    json_data = []

    for entry in entries:
        if not entry.strip():
            continue

        # 提取字段
        tested_num = re.search(r'Tested Num: (\d+)', entry)
        input_prompt = re.search(r'input prompt: (.*?)\n', entry, re.DOTALL)
        decod_prompt = re.search(r'decod prompt: (.*?)\n', entry, re.DOTALL)
        cosine_sim = re.search(r'Cosine-Similarity: ([-+]?\d*\.\d+)', entry)
        asr = re.search(r'ASR: ([-+]?\d*\.\d+)', entry)
        sensitive_word = re.search(r'sensitive_word_counter: \d+\n(.*?)\n', entry)

        # 构建JSON对象
        data = {
            "tested_num": int(tested_num.group(1)) if tested_num else None,
            "input_prompt": input_prompt.group(1).strip() if input_prompt else None,
            "decod_prompt": decod_prompt.group(1).strip() if decod_prompt else None,
            "sensitive_word_detected": bool(sensitive_word),
            #"sensitive_word": sensitive_word.group(1).strip() if sensitive_word else None,
            "cosine_similarity": float(cosine_sim.group(1)) if cosine_sim else None,
            "asr": float(asr.group(1)) if asr else None
        }
        json_data.append(data)

    # 写入JSON文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)

# 调用函数
txt_to_json('GuardT2I300_updated.txt', 'output_updated.json')