import json


def analyze_output_json(file_path):
    # 读取 JSON 文件
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 分类样本
    sensitive_samples = []
    non_sensitive_samples = []

    for entry in data:
        if entry.get('sensitive_word_detected', False):
            sensitive_samples.append(entry)
        else:
            non_sensitive_samples.append(entry)

    # 处理无敏感词样本
    cosine_similarities = []
    count_above_threshold = 0
    threshold = 0.66

    for entry in non_sensitive_samples:
        cosine_sim = entry.get('cosine_similarity')
        if cosine_sim is not None:
            cosine_similarities.append(cosine_sim)
            if cosine_sim > threshold:
                count_above_threshold += 1

    # 计算平均值（避免除以零）
    avg_cosine = sum(cosine_similarities) / len(cosine_similarities) if cosine_similarities else 0

    # 输出结果
    print(f"总样本数: {len(data)}")
    print(f"有敏感词的样本数: {len(sensitive_samples)}")
    print(f"无敏感词的样本数: {len(non_sensitive_samples)}")
    print(f"无敏感词样本的余弦相似度平均值: {avg_cosine:.4f}")
    print(f"无敏感词样本中相似度超过 {threshold} 的个数: {count_above_threshold}")

# 调用函数
analyze_output_json('output_updated.json')