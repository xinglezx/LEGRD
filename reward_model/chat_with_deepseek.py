import requests
import os
import json
import sys
import re
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from prompt_template import *
import numpy as np
import argparse
import torch as th
import time
import random
from openai import OpenAI

# 初始化 DeepSeek 客户端
client = OpenAI(
    api_key="sk-0e239fbdd14d446aa2318b1c80f3e5cf",
    base_url="https://api.deepseek.com",
)


def clean_json_output(output):
    """
    清理API输出，移除开头的 'json' 和结尾的 '''''
    """
    # 按行分割输出
    lines = output.split('\n')

    # 移除开头的 'json'
    if lines and 'json' in lines[0]:
        lines = lines[1:]

    # 移除结尾的 '''''
    if lines and '```' in lines[-1]:
        lines = lines[:-1]

    clean_content = '\n'.join(lines)
    try:
        parsed_json = json.loads(clean_content)
        formated_json = json.dumps(parsed_json, ensure_ascii=False, indent=2)
        return formated_json
    except json.JSONDecodeError:
        return clean_content

def inference_with_retry(model, messages, temperature=0.0, max_retries=5, retry_delay=2, n=1):
    """使用重试机制调用 DeepSeek 模型生成回复"""
    out_contents = []
    for _ in range(n):
        for attempt in range(max_retries):
            try:
                # 调用 DeepSeek 模型
                completion = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    response_format={'type': 'json_object'}
                )
                raw_content = completion.choices[0].message.content
                json_content = clean_json_output(raw_content)
                out_contents.append(json_content)
                break
            except Exception as e:
                # 对于所有异常，尝试重试
                print(f"调用 DeepSeek API 失败 (尝试 {attempt + 1}/{max_retries}): {e}")
                time.sleep(retry_delay)
                # 指数退避策略
                retry_delay *= 2
                # 添加随机抖动避免所有客户端同时重试
                time.sleep(random.uniform(0.1, 0.5))
        else:
            print(f"❌❌ 重试 {max_retries} 次后仍然失败")
            out_contents.append(None)

    return out_contents


def inference(model, message, temperature, host, n=1, seed=None):
    # 忽略host参数，直接使用DeepSeek API
    return inference_with_retry(model, message, temperature, n=n)


def safe_json_parse(json_str):
    """更健壮的 JSON 解析函数"""
    if not json_str:
        return None

    # 尝试直接解析JSON
    try:
        parsed_json = json.loads(json_str)
        formated_json = json.dumps(parsed_json, ensure_ascii=False, indent=2)
        return json.loads(formated_json)
    except json.JSONDecodeError:
        # 尝试修复常见的格式问题
        try:
            # 替换单引号为双引号
            json_str = json_str.replace("'", '"')
            # 移除函数定义中的换行符
            # json_str = re.sub(r'def (\w+)\(([^)]*)\):\s*', r'def \1(\2): ', json_str)
            # # 移除多余的换行符
            # json_str = re.sub(r'\s*\n\s*', ' ', json_str)
            # return json.loads(json_str)
            parsed_json = json.loads(json_str)
            formated_json = json.dumps(parsed_json, ensure_ascii=False, indent=2)
            return json.loads(formated_json)
        except json.JSONDecodeError:
            # 最后尝试使用ast.literal_eval
            try:
                import ast
                #return ast.literal_eval(json_str)
                parsed_obj = ast.literal_eval(json_str)
                formated_json = json.dumps(parsed_obj, ensure_ascii=False, indent=2)
                return json.loads(formated_json)
            except:
                return None


def callgpt(map_name, save_dir, save=True, id=0, use_recheck=False, n=0, port=None, seed=None, factor=True):
    prompt = Mujoco_prompt(map_name, factor=factor)
    message = prompt.get_message()
    all_message = prompt.get_message()
    start_idx = len(all_message)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    recheck_message = [
        {'role': 'user', 'content': "You have generated several evaluation functions. \
Please summarize them and generate a new evaluation function that incorporates all the evaluation factors.\
If there are other important evaluation factors, please include them as well."}, ]
    if n == 1:
        recheck_message = []

    model = 'deepseek-chat'  # 使用DeepSeek模型
    init_temperature = 1.0
    check_temperature = 0.3
    host = None
    out_content = inference(model, message, init_temperature, host, n=n, seed=seed)
    message.append({'role': 'assistant', 'content': str(out_content)})
    all_message.append({'role': 'assistant', 'content': str(out_content)})
    print(out_content)
    check_phases = len(recheck_message) if len(recheck_message) > 0 else 1

    for i in range(check_phases):
        if len(recheck_message) > 0:
            new_content = recheck_message.pop(0)['content']
            message.append({'role': 'user', 'content': new_content})
            all_message.append({'role': 'user', 'content': new_content})
            out_content = inference(model, message, check_temperature, host, seed=seed)
            print(out_content)
            message.append({'role': 'assistant', 'content': str(out_content)})
            all_message.append({'role': 'assistant', 'content': str(out_content)})

        for recheck_count in range(5):
            pass_check, error_idx, error_content, factor_num = prompt.factor_check(out_content)
            if pass_check:
                break
            if recheck_count == 0:
                message[-1] = {'role': 'assistant', 'content': out_content[error_idx]}
                message.append({'role': 'user', 'content': error_content})
                all_message.append({'role': 'user', 'content': error_content})
            else:
                message[-2] = {'role': 'assistant', 'content': out_content[error_idx]}
                message[-1] = {'role': 'user', 'content': error_content}
                all_message.append({'role': 'user', 'content': error_content})
            out_content = inference(model, message, check_temperature, host, seed=seed)
            all_message.append({'role': 'assistant', 'content': str(out_content)})
            print(out_content)

        if save and pass_check:
            np.save(save_dir + f'/response_{id}.npy', out_content)
            np.save(save_dir + f'/dialog_{id}.npy', all_message)
            np.save(save_dir + f'/factor_num_{id}.npy', factor_num)


def callgpt_for_graph(map_name, save_dir, save=True, id=0, port=None, seed=None, use_recheck=True):
    """使用LLM生成环境图结构定义"""
    prompt = Mujoco_graph_prompt(map_name)
    message = prompt.get_message()
    all_message = prompt.get_message()
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 定义自检提示消息
    recheck_message = [
        {'role': 'user', 'content': "You have generated a graph structure definition. Please check if the graph structure comprehensively represents all the components and relationships in the environment. Ensure that all nodes and edges are properly defined, and there are no missing or redundant elements."},
        {'role': 'user', 'content': "Please verify that the edge attributes correctly encode the relationships between components, including any physical connections, dependencies, or interactions. Make sure the graph structure is logically consistent with the actual environment."},
    ]
    
    model = 'deepseek-chat'  # 使用DeepSeek模型
    init_temperature = 1.0
    check_temperature = 0.3
    host = None
    
    # 生成图结构定义
    out_content = inference(model, message, init_temperature, host, seed=seed)
    message.append({'role': 'assistant', 'content': str(out_content)})
    all_message.append({'role': 'assistant', 'content': str(out_content)})
    print("Initial graph definition:", out_content)
    
    # 执行自检提示阶段
    if use_recheck:
        check_phases = len(recheck_message)
        for i in range(check_phases):
            # 发送自检提示
            new_content = recheck_message.pop(0)['content']
            message.append({'role': 'user', 'content': new_content})
            all_message.append({'role': 'user', 'content': new_content})
            
            # 获取模型响应
            out_content = inference(model, message, check_temperature, host, seed=seed)
            all_message.append({'role': 'assistant', 'content': str(out_content)})
            message.append({'role': 'assistant', 'content': str(out_content)})
            print(f"Self-check response {i+1}: {out_content}")
    
    # 验证并修正图结构定义
    graph_definition = None
    for recheck_count in range(5):
        pass_check, error_idx, error_content, graph_definition = prompt.graph_check(out_content)
        if pass_check:
            break
        
        print(f"Graph check failed ({recheck_count+1}/5): {error_content}")
        
        # 发送错误消息进行修正
        if recheck_count == 0:
            message[-1] = {'role': 'assistant', 'content': out_content[error_idx]}
            message.append({'role': 'user', 'content': error_content})
            all_message.append({'role': 'user', 'content': error_content})
        else:
            message[-2] = {'role': 'assistant', 'content': out_content[error_idx]}
            message[-1] = {'role': 'user', 'content': error_content}
            all_message.append({'role': 'user', 'content': error_content})
        
        out_content = inference(model, message, check_temperature, host, seed=seed)
        all_message.append({'role': 'assistant', 'content': str(out_content)})
        print("Corrected graph definition:", out_content)
    
    # 保存结果
    if save and pass_check and graph_definition:
        # 保存原始响应
        np.save(save_dir + f'/graph_response_{id}.npy', out_content)
        np.save(save_dir + f'/graph_dialog_{id}.npy', all_message)
        
        # 单独保存图结构定义为JSON文件，方便后续加载
        graph_json_path = save_dir + f'/graph_definition_{id}.json'
        with open(graph_json_path, 'w', encoding='utf-8') as f:
            json.dump(graph_definition, f, ensure_ascii=False, indent=2)
        
        print(f"✅ 图结构定义已成功保存到 {graph_json_path}")
    
    return graph_definition