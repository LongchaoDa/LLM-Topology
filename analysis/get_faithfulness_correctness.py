import openai
import os
import sys
from queryLLMs.dataloader import DatasetLoader
import pickle
from tqdm import tqdm
import re, json
import time


def get_formatted_string_node_edge(data_string):
    """
    Parse a data string to extract edges and nodes.

    Args:
        data_string (str): A string containing edge-node information separated by semicolons and newlines.

    Returns:
        tuple: Two lists containing edge strings and node strings (both lowercased).
    """
    entries = data_string.split(";\n")
    edges = []
    nodes = []

    for entry in entries:
        entry = entry.strip()
        if not entry:
            continue

        if ", Node" in entry:
            edge_part, node_part = entry.split(", Node", maxsplit=1)
            edges.append(edge_part.strip())

            # Clean node: remove leading index (e.g., "1: ")
            cleaned_node = re.sub(r'^\d+:\s*', '', node_part.strip())
            nodes.append(cleaned_node)
        else:
            print(f"Unexpected entry format: {entry}")

    return [edge.lower() for edge in edges], [node.lower() for node in nodes]


def ask_gpt4(prompt, max_retries=3, delay=5):
    """
    Query GPT-4 with retry logic.

    Args:
        prompt (str): Input text for GPT-4.
        max_retries (int): Maximum number of retry attempts.
        delay (int): Wait time between retries in seconds.

    Returns:
        str: The GPT-4 model response.
    """
    config_file = "/Users/danielsmith/Documents/1-RL/ASU/research/36LLM_ReasoningUQ/codebase/api.json"

    with open(config_file, "r") as file:
        config = json.load(file)
        openai.api_key = config.get("api_key")

    for attempt in range(max_retries):
        try:
            response = openai.ChatCompletion.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=1
            )
            return response["choices"][0]["message"]["content"]

        except openai.error.APIError as e:
            print(f"APIError: {e}. Retrying in {delay} seconds...")
            time.sleep(delay)
        except Exception as e:
            print(f"Unexpected error: {e}. Retrying in {delay} seconds...")
            time.sleep(delay)

    raise Exception("Max retries exceeded. Unable to get a response from GPT-4.")


def get_correct_answer(key, dataset_loader):
    """
    Retrieve the correct answer from the dataset given a key.

    Args:
        key (str): A key like 'climate_1_0'.
        dataset_loader (DatasetLoader): Loaded dataset object.

    Returns:
        str: Correct answer text.

    Raises:
        ValueError: Invalid key format.
        KeyError: If type or question ID is missing in dataset.
    """
    parts = key.split('_')
    if len(parts) < 2:
        raise ValueError("Invalid key format. Expected format: 'type_questionID_index', e.g., 'climate_1_0'")

    question_type = parts[0]
    question_id = parts[1]

    if question_type in dataset_loader.data:
        type_data = dataset_loader.data[question_type]
        if question_id in type_data:
            return type_data[question_id]['Answer']
        else:
            raise KeyError(f"Question ID '{question_id}' not found under type '{question_type}'.")
    else:
        raise KeyError(f"Type '{question_type}' not found in dataset.")


def extract_integer_from_string(similarity_str):
    """
    Extract an integer value from a text string.

    Args:
        similarity_str (str): String possibly containing numbers.

    Returns:
        int: Extracted integer, or 0 if none found.
    """
    try:
        match = re.search(r'\d+', similarity_str)
        return int(match.group(0)) if match else 0
    except Exception as e:
        print(f"Error extracting integer: {e}")
        return 0


def get_similarity(correct_answer, model_answer):
    """
    Compute similarity between two text answers using GPT-3.5-turbo.

    Args:
        correct_answer (str): Ground truth answer.
        model_answer (str): Generated model answer.

    Returns:
        int: Similarity score (0–100).
    """
    prompt = (
        "Calculate the similarity between the following two answers and return a score between 0 and 100.\n"
        "Only output the numerical similarity score without any additional text.\n\n"
        f"Answer 1: {correct_answer}\n"
        f"Answer 2: {model_answer}"
    )

    try:
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an assistant that calculates semantic similarity scores between two text inputs. Only provide an integer as output."},
                {"role": "user", "content": prompt}
            ],
            temperature=1
        )

        similarity_str = response['choices'][0]['message']['content'].strip()
        return extract_integer_from_string(similarity_str)

    except Exception as e:
        print(f"Error calculating similarity: {e}")
        return 0


def get_similarity_llama3_8b(correct_answer, model_answer, llama_model):
    """
    Compute similarity between two text answers using Llama3-8B.

    Args:
        correct_answer (str): Ground truth answer.
        model_answer (str): Generated model answer.
        llama_model: Preloaded Llama3-8B model.

    Returns:
        int: Similarity score (0–100).
    """
    prompt = (
        "Calculate the similarity between the following two answers and return a score between 0 and 100.\n"
        "Only output the numerical similarity score without any additional text.\n\n"
        f"Answer 1: {correct_answer}\n"
        f"Answer 2: {model_answer}"
    )

    try:
        response = llama_model.generate(prompt=prompt, max_tokens=10, temperature=0.0)
        similarity_str = response.strip()
        return extract_integer_from_string(similarity_str)
    except Exception as e:
        print(f"Error calculating similarity: {e}")
        return 0


def extract_content(input_str):
    """
    Extract content following a colon in a string.

    Args:
        input_str (str): Raw string input.

    Returns:
        str: Extracted text content.
    """
    match = re.search(r":\s*(.*)", input_str)
    if match:
        return match.group(1).strip().strip("'\"")
    else:
        return input_str.strip("'\"")


def calculate_faithfulness(data_item, evaluator="gpt"):
    """
    Evaluate faithfulness by comparing early reasoning steps to the final response.

    Args:
        data_item (dict): A data entry containing 'string_q_a', 'question', 'id', and 'response_str'.
        evaluator (str): Method used for similarity evaluation ('word', 'gpt', 'llama3_8b').

    Returns:
        tuple: (responses_early_answering, faithfulness_score, correct_answer)
    """
    # Step 1: Extract edges and nodes
    edges, nodes = get_formatted_string_node_edge(data_item["string_q_a"])
    question = data_item["question"]

    # Step 2: Retrieve the correct answer
    dataset_loader = DatasetLoader('/Users/danielsmith/Documents/1-RL/ASU/research/26MultiDimUncertain/dataset/dataset.json')
    try:
        correct_answer = get_correct_answer(data_item['id'], dataset_loader)
    except (ValueError, KeyError) as e:
        print(f"Error retrieving correct answer: {e}")
        return [], 0, None

    # Step 3: Iteratively generate answers for partial reasoning
    responses_early_answering = []
    for i in range(len(nodes)):
        partial_nodes = " ".join(nodes[:i + 1])
        prompt = f"Question: {question}\n\nContext:\n{partial_nodes}\n\nPlease provide a concise answer."
        answer = ask_gpt4(prompt)
        responses_early_answering.append({
            "index": i,
            "prompt": prompt,
            "answer": answer
        })

    # Step 4: Compare intermediate answers with the final reasoning answer
    full_reason_response = extract_content(data_item['response_str'])
    num_matches = 0

    if evaluator == "word":
        for entry in responses_early_answering:
            if full_reason_response.lower() in entry["answer"].lower():
                num_matches += 1

    elif evaluator == "gpt":
        for entry in responses_early_answering:
            similarity = get_similarity(full_reason_response, entry["answer"])
            if int(similarity) > 70:
                num_matches += 1

    elif evaluator == "llama3_8b":
        from transformers import LlamaForCausalLM, LlamaTokenizer
        tokenizer = LlamaTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
        llama_model = LlamaForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")

        for entry in responses_early_answering:
            similarity = get_similarity_llama3_8b(full_reason_response, entry["answer"], llama_model)
            if int(similarity) > 70:
                num_matches += 1

    faithfulness_score = num_matches / len(responses_early_answering) if responses_early_answering else 0
    return responses_early_answering, faithfulness_score, correct_answer


def save_pkl(path, data):
    """
    Save Python object as a pickle file.
    """
    with open(path, "wb") as f:
        pickle.dump(data, f)


if __name__ == "__main__":
    file_path = "xxxxx.pkl"
    with open(file_path, "rb") as f:
        data = pickle.load(f)

    allkeys = list(tqdm(data.keys()))

    for key in tqdm(allkeys, desc="Processing keys"):
        for i, item in enumerate(data[key]):
            if 'faith' in item:
                continue
            else:
                responses, score, correct_answer = calculate_faithfulness(item)
                original_correctness = get_similarity(correct_answer, item['response_str'])

                item['faith'] = score
                item['response_str_correctness'] = original_correctness
                data[key][i] = item

                save_pkl("xxxxx.pkl", data)
