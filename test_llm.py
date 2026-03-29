# -*- coding: utf-8 -*-
# @Time    : 2026/3/29 18:22
# @Author  : rain.li
# @File    : test_llm.py
# @Desc    :
import requests

url = "http://127.0.0.1:12345/v1/chat/completions"
headers = {"Content-Type": "application/json"}
payload = {
    "model": "llm_models_file/qwen3-0.6b",
    "messages": [
        {"role": "system", "content": "你是一个有帮助的助手。"},
        {"role": "user", "content": "用一句话解释什么是大语言模型。"},
    ],
    "temperature": 0.7,
    "max_tokens": 256,
}

response = requests.post(url, json=payload, headers=headers)
print("状态码:", response.status_code)
print("模型回复:", response.json()["choices"][0]["message"]["content"])