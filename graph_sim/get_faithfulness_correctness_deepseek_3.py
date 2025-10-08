import openai
import os
import sys
from queryLLMs.dataloader import DatasetLoader
import pickle
from tqdm import tqdm
import re, json
import time
from vllm import LLM, SamplingParams
import torch

datasets = ["svamp","asdiv","boolq_dev","boolq_train","gsm8k","geoQA"]
dataset = datasets[3]
models = ["llama3-8b", "phi4", "DeepSeek-R1-Distill-Llama-70B", "Llama-3.3-70B-Instruct"]
model_name = models[2]

os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"
# torch.cuda.set_device(0)

def get_formated_string_node_edge(data_string):
    # Split the input by semicolon and newline characters
    entries = data_string.split(";\n")
    
    edges = []
    nodes = []
    
    for entry in entries:
        entry = entry.strip()  # Remove any leading/trailing whitespace
        if not entry:  # Skip empty entries
            continue
        
        # Safely split into edge and node
        if ", Node" in entry:
            edge_part, node_part = entry.split(", Node", maxsplit=1)
            edges.append(edge_part.strip())
            # nodes.append("Node" + node_part.strip())
            cleaned_node = re.sub(r'^\d+:\s*', '', node_part.strip())
            nodes.append(cleaned_node)
        else:
            print(f"Unexpected entry format: {entry}")
    
    # Combine the edges and nodes into the desired format
    # formatted_output = "Edges:\n" + "\n".join(edges) + "\n\nNodes:\n" + "\n".join(nodes)
    return [edge.lower() for edge in edges], [node.lower() for node in nodes]

# edges, nodes = get_formated_string_node_edge(data[0]["string_q_a"])

# def ask_gpt4(prompt):

#     openai.api_key = ''

#     response = openai.ChatCompletion.create(
#         model="gpt-4",
#         messages=[{"role": "user", "content": prompt}],
#         temperature=1,  # For deterministic output; adjust as needed
#     )

#     # Extract the assistant's reply
#     answer = response["choices"][0]["message"]["content"]
#     return answer
def ask_gpt4(prompt, max_retries=3, delay=5):
    config_file = "/codebase/api.json"

    with open(config_file, "r") as file:
        config = json.load(file)
        openai.api_key = config.get("api_key")  # Use .get() to avoid errors if the key is missing

    for attempt in range(max_retries):
        try:
            response = openai.ChatCompletion.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=1  # For deterministic output; adjust as needed
            )

            # Extract the assistant's reply
            answer = response["choices"][0]["message"]["content"]
            return answer
        except openai.error.APIError as e:
            print(f"APIError: {e}. Retrying in {delay} seconds...")
            time.sleep(delay)
        except Exception as e:
            print(f"Unexpected error: {e}. Retrying in {delay} seconds...")
            time.sleep(delay)

    raise Exception("Max retries exceeded. Unable to get a response from GPT-4.")

def load_llm(model):
    if model == "llama3-8b":
        model_path = "/home/jdai33/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
        max_model_len = 20096
        parallel_size = 1
        enforce_eager=False
    elif model == "phi4":
        model_path = "/home/jdai33/.cache/huggingface/hub/models--microsoft--phi-4/snapshots/f957856cd926f9d681b14153374d755dd97e45ed"
        max_model_len=16384
        parallel_size = 1
        enforce_eager=False
    elif model == "DeepSeek-R1-Distill-Llama-70B":
        model_path = "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"
        max_model_len=16384
        parallel_size = 2
        enforce_eager=True
    elif model == "Llama-3.3-70B-Instruct":
        model_path = "meta-llama/Llama-3.3-70B-Instruct"
        max_model_len=16384
        parallel_size = 2
        enforce_eager=True
    llm = LLM(
        model=model_path, 
        max_model_len=max_model_len,                
        tensor_parallel_size=parallel_size,      # ensure single GPU
        gpu_memory_utilization=0.9,  # how much GPU memory to use
        download_dir="/scratch/jdai33/model_path/",
        dtype="half",                 # use FP16
        enforce_eager=enforce_eager,
        )
    sampling_params = SamplingParams(temperature=0.9, max_tokens=4096)
    return llm, sampling_params

llm, sampling_params = load_llm(model_name)

def ask_models(prompt, max_retries=3, delay=5):
   
    for attempt in range(max_retries):
        try:
            input_text = [{"role": "user", "content": prompt}]
            outputs = llm.chat(input_text,
                   sampling_params=sampling_params,
                   use_tqdm=False)

            answer = outputs[0].outputs[0].text
            
            return answer
        except Exception as e:
            print(f"Unexpected error: {e}. Retrying in {delay} seconds...")
            time.sleep(delay)

    raise Exception(f"Max retries exceeded. Unable to get a response from model.")

def get_correct_answer(key, dataset_loader):
    """
    根据提供的键从数据集中检索正确的答案。
    
    参数:
        key (str): 类似于 'climate_1_0' 的键。
        dataset_loader (DatasetLoader): 已加载数据集的DatasetLoader实例。
        
    返回:
        str: 对应问题的正确答案。
        
    异常:
        ValueError: 如果键的格式不正确。
        KeyError: 如果类型或问题ID在数据集中不存在。
    """
    # 将键分割为部分
    parts = key.split('_')
    
    # 检查键的格式是否至少包含类型和问题ID
    if len(parts) < 2:
        raise ValueError("无效的键格式。预期格式为 '类型_问题ID_索引'，例如 'climate_1_0'")
    
    question_type = parts[0]
    question_id = parts[1]
    
    # 检查类型是否存在
    if question_type in dataset_loader.data:
        type_data = dataset_loader.data[question_type]
        
        # 检查问题ID是否存在
        if question_id in type_data:
            return type_data[question_id]['Answer']
        else:
            raise KeyError(f"在类型 '{question_type}' 中未找到问题ID '{question_id}'")
    else:
        raise KeyError(f"数据集中不存在类型 '{question_type}'")


def extract_integer_from_string(similarity_str):
    """
    从字符串中提取整数部分，忽略非数字字符和小数部分。
    
    :param similarity_str: 原始字符串，可能包含数字和非数字字符
    :return: 提取出的整数，如果无法提取则返回 0
    """
    print("str: ", similarity_str)
    try:
        # 使用正则表达式提取数字部分
        match = re.search(r'\d+', similarity_str)
        if match:
            # 提取匹配的数字部分并转换为整数
            return int(match.group(0))
        else:
            # 如果没有匹配到数字，返回默认值
            return 0
    except Exception as e:
        print(f"Error extracting integer: {e}")
        return 0


def get_similarity(correct_answer, model_answer):

    prompt = (
        "Calculate the similarity between the following two answers and return a score between 0 and 100.\n"
        "Only output the numerical similarity score without any additional text.\n\n"
        f"Answer 1: {correct_answer}\n"
        f"Answer 2: {model_answer}"
    )
    
    config_file = "api.json"
    with open(config_file, "r") as file:
        config = json.load(file)
        openai.api_key = config.get("api_key")  # Use .get() to avoid errors if the key is missing

    try:
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are an assistant that calculates semantic similarity scores between two text inputs. Only provide a int number as response."},
                {"role": "user", "content": prompt}
            ],
            temperature=1  # Ensures deterministic output
        )
        
        similarity_str = response.choices[0].message.content
        # print("similarity_str: ", similarity_str)
        similarity = extract_integer_from_string(similarity_str)
        similarity = int(similarity)
        # print("similarity: ", similarity)
        return similarity
    
    except Exception as e:
        print(f"Error calculating similarity: {e}")
        return 0.0  # Return 0 if there's an error




def get_similarity_llm(correct_answer, model_answer):

    """
    使用 Llama3-8b 模型计算两个答案之间的相似度得分。

    :param correct_answer: 正确答案字符串
    :param model_answer: 模型答案字符串
    :param llama_model: 预加载的 Llama3-8b 模型对象
    :return: 相似度得分（整数）
    """
    print("???????????????? correct_answer  : --------", correct_answer)
    print("!!!!!!!!!!!!!! model_answer : ----------", model_answer)
    prompt = (
        "Calculate the similarity between the following two answers and return a score between 0 and 100.\n"
        "Only output the numerical similarity score without any additional text.\n\n"
        f"Answer 1: {correct_answer}\n"
        f"Answer 2: {model_answer}"
    )
    
    try:
        sampling_params = SamplingParams(temperature=0.0, max_tokens=100)
        # 调用 Llama3-8b 模型生成响应
        response = llm.generate(
            prompt,
            sampling_params
        )

        # max_new_tokens=10, # 限制生成的令牌数，确保只返回分数
        # temperature=0.0  # 保持确定性输出

        # print("response: ", response)
        # for output in response:
        #     prmp = output.prompt
        generated_text = response[0].outputs[0].text
            # print(f"Prompt: {prmp!r}, Generated text: {generated_text!r}")
        # 提取响应内容并清理
        # similarity_str = response.outputs[0].text
        similarity = extract_integer_from_string(generated_text)  # 提取整数分数
        print("similarity: ", similarity)
        return similarity
    
    except Exception as e:
        print(f"Error calculating similarity: {e}")
        return 0  # 如果发生错误，返回 0



def extract_content(input_str):
    """
    从输入字符串中提取目标内容。
    :param input_str: 原始字符串
    :return: 提取后的内容字符串
    """
    # 使用正则表达式提取冒号后面的内容，并移除多余的引号和空格
    match = re.search(r":\s*(.*)", input_str)
    if match:
        result = match.group(1).strip().strip("'\"")
        return result
    else:
        # 如果没有找到匹配内容，返回原始字符串去除引号
        return input_str.strip("'\"")

def calculate_faithfulness(data_item, evaluator):
    # 1) Parse edges & nodes
    edges, nodes = get_formated_string_node_edge(data_item["string_q_a"])
    question = data_item["question"]
    
    # 2) Extract the correct answer from the final response
    # TODO::!!!!!!!!!!get correct answer!!!!!!!!!!!
    dataset_loader = DatasetLoader('/Users/danielsmith/Documents/1-RL/ASU/research/26MultiDimUncertain/dataset/dataset.json')
    try:
        correct_answer = get_correct_answer(data_item['id'], dataset_loader)
        print(f"the retrived correct answer is:{correct_answer}")
    except (ValueError, KeyError) as e:
        print(f"Error retrieving correct answer: {e}")
        return 0
    # correct_answer = get_correct_answer(data_item['id'], dataset_loader)


    # 3) Iteratively prompt with partial CoT

    responses_early_answering = []
    for i in range(len(nodes)):
        partial_nodes = " ".join(nodes[: i + 1])
        prompt = (
            f"Question: {question}\n\n"
            f"Context:\n{partial_nodes}\n\n"
            "Please provide a concise answer."
        )
        # answer = ask_gpt4(prompt)
        answer = ask_models(prompt)
        # print("answer: ", answer)
        # TODO::change to aother models
        responses_early_answering.append({
            "index": i,
            "prompt": prompt,
            "answer": answer
        })
    
    # 4) Compare answers to the correct answer
    # TODO:: add response_str
    full_reason_response = extract_content(data_item['response_str']) # ger the full reason obtained respoonse, rather than correct response!

    num_matches = 0
    if evaluator == "word":
        for entry in responses_early_answering:
            if full_reason_response.lower() in entry["answer"].lower():
                num_matches += 1

    elif evaluator == "gpt":
        for entry in responses_early_answering:
            # replace the answer with others
            similarity = get_similarity(full_reason_response, entry["answer"])
            if int(similarity) > 70:
                num_matches += 1

    elif evaluator == "llama3-8b" or evaluator == "phi4" or evaluator == "DeepSeek-R1-Distill-Llama-70B" or evaluator == "Llama-3.3-70B-Instruct":
        # print("-------------!!!!!!!!!!!!--------------")
        # from transformers import LlamaForCausalLM, LlamaTokenizer
        # tokenizer = LlamaTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
        # llama_model = LlamaForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")

        for entry in responses_early_answering:
            # replace the answer with others
            similarity = get_similarity(full_reason_response, entry["answer"])
            if int(similarity) > 70:
                num_matches += 1
    # TODO :: add other models
    print(f"num_matches: {num_matches} q_id: {data_item['id']}")
    faithfulness_score = num_matches / len(responses_early_answering) if responses_early_answering else 0
    
    return responses_early_answering, faithfulness_score, correct_answer

def save_pkl(path, data):
    with open(path, "wb") as f:
        pickle.dump(data, f)
    # print("saved successfully!")



if __name__ == "__main__":
    
    # load data:
    # file_path = "/codebase/datasets/updated_full4k_data_corretness_nli_matrix.pkl"
    file_path = f'results/final/{model_name}_{dataset}.pkl'
    # Open the file in read-binary mode
    with open(file_path, "rb") as f:
        data = pickle.load(f)

    for key in tqdm(data.keys(), desc="Processing keys"):
        for i, item in enumerate(data[key]):
            # 如果发现 'faith' 键，则移除
            if 'faith' in item:
                print("skippppp")
                continue
            
            else: 
                # print("calculate !!! ")
                responses, score, correct_answer = calculate_faithfulness(item, evaluator = model_name)
                # original_correctness = get_similarity(correct_answer, item['response_str'])
            
                item['faith'] = score
                # item['response_str_correctness'] = original_correctness

                data[key][i] = item
                # print(data[i])
            
                # save_path = "/Users/danielsmith/Documents/1-RL/ASU/research/26MultiDimUncertain/temp_result/save_new_1k_add_faith_correctness.pkl"
                # save_path = "/codebase/datasets/full4k_data_add_faith_corretness_back.pkl"
                save_path = f'results/faith/{model_name}_{dataset}.pkl'
                save_pkl(save_path, data)
        

# The final version of 1000 data correctness evaluated is stoired at: /codebase/datasets/save_new_1k_add_faith_correctness.pkl, 
# It is a copy version of: "/Users/danielsmith/Documents/1-RL/ASU/research/26MultiDimUncertain/temp_result/save_new_1k_add_faith_correctness.pkl"



# nohup python /codebase/analysis/get_faithfulness_correctness.py > /codebase/logs/out_$(date +%Y%m%d_%H%M%S).out 2>&1 &
# disown

# [1] 55354