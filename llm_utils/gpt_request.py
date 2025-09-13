import os
from openai import OpenAI
import requests
import base64
import cv2
import numpy as np
from mimetypes import guess_type

openai_api_key = 'sk-nKlNZKxYARLvGPAbkdGixV1GObJVo2aSgQ2hA4mIhpKeBdGR'
openai_api_base = os.environ.get('OPENAI_API_BASE', 'https://api.chatanywhere.tech/v1')

gpt_client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base
)

def local_image_to_data_url(image):
    if isinstance(image, str):
        mime_type, _ = guess_type(image)
        with open(image, "rb") as image_file:
            base64_encoded_data = base64.b64encode(image_file.read()).decode('utf-8')
        return f"data:{mime_type};base64,{base64_encoded_data}"
    elif isinstance(image, np.ndarray):
        base64_encoded_data = base64.b64encode(cv2.imencode('.jpg', image)[1]).decode('utf-8')
        return f"data:image/jpeg;base64,{base64_encoded_data}"

def gptv_response(text_prompt, image_prompt, system_prompt=""):
    prompt = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': [
            {'type': 'text', 'text': text_prompt},
            {'type': 'image_url', 'image_url': {'url': local_image_to_data_url(image_prompt)}}
        ]}
    ]
    response = gpt_client.chat.completions.create(
        model="gemini-2.5-flash-nothinking",  # 或 chatanywhere 支持的 vision 模型名
        # model="gemini-1.5-flash-latest",
        messages=prompt,
        max_tokens=1000
    )
    return response.choices[0].message.content

def gpt_response(text_prompt, system_prompt=""):
    prompt = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': text_prompt}
    ]
    response = gpt_client.chat.completions.create(
        model="gemini-2.5-flash-nothinking",  # 或 chatanywhere 支持的模型名
        # model="gemini-1.5-flash-latest",
        messages=prompt,
        max_tokens=1000
    )
    return response.choices[0].message.content


