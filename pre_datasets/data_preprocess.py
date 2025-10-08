from datasets import load_dataset
import json
import xml.etree.ElementTree as ET
import re

def preprocess_gsm8k(output_filename):
    # only answer number
    # Load dataset
    ds = load_dataset("openai/gsm8k", "main")
    
    # Initialize dictionary
    formatted_data = {"grade school math": {}}
    
    # Process dataset and format it accordingly
    for i, item in enumerate(ds['train'], start=1):  # Assuming 'train' split is needed
        question = item.get("question", "")
        answer_match = re.search(r'####\s*(\d+)', item["answer"])
        answer = answer_match.group(1) if answer_match else ""
        # answer = item.get("answer", "")
        
        formatted_data["grade school math"][str(i)] = {
            "Question": question,
            "Answer": answer
        }
    
    # Save to JSON file
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(formatted_data, f, indent=2, ensure_ascii=False)
    
    print(f"Preprocessing complete. Data saved to {output_filename}")

def preprocess_svamp(filename,output_filename):
    # Load SVAMP dataset
    with open(filename, "r", encoding="utf-8") as f:
        svamp_data = json.load(f)

    # Initialize formatted structure
    formatted_data = {}
    # Track indices for each type
    index_tracker = {}

    # Process dataset
    for item in svamp_data:
        q_type = item["Type"]
        question = f"{item['Body']} {item['Question']}"
        answer = item["Answer"]
        
        if q_type not in formatted_data:
            formatted_data[q_type] = {}
            index_tracker[q_type] = 1
        
        formatted_data[q_type][str(index_tracker[q_type])] = {
            "Question": question,
            "Answer": answer
        }
        
        index_tracker[q_type] += 1

    # Save to JSON file
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(formatted_data, f, indent=2, ensure_ascii=False)

    print(f"Preprocessing complete. Data saved to {output_filename}")

def preprocess_asdiv(filename,output_filename):
    # Load ASDIV dataset
    with open(filename, "r", encoding="utf-8") as f:
        tree = ET.parse(f)
        root = tree.getroot()

    # Initialize formatted structure
    formatted_data = {}

    # Track indices for each type
    index_tracker = {}

    # Process dataset
    for problem in root.findall(".//Problem"):
        q_type = problem.find("Solution-Type").text
        body = problem.find("Body").text
        question = problem.find("Question").text
        answer = problem.find("Answer").text
        full_question = f"{body} {question}"
        
        if q_type not in formatted_data:
            formatted_data[q_type] = {}
            index_tracker[q_type] = 1
        
        formatted_data[q_type][str(index_tracker[q_type])] = {
            "Question": full_question,
            "Answer": answer
        }
        
        index_tracker[q_type] += 1

    # Save to JSON file
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(formatted_data, f, indent=2, ensure_ascii=False)

    print(f"Preprocessing complete. Data saved to {output_filename}")

# Load and process BoolQ dataset
def preprocess_boolq(filename, output_filename):
    # add ?
    formatted_data = {}
    index_tracker = {}
    
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            q_type = item["title"]
            full_question = f"{item['passage']} {item['question']}?"
            answer = item["answer"]
            
            if q_type not in formatted_data:
                formatted_data[q_type] = {}
                index_tracker[q_type] = 1
            
            formatted_data[q_type][str(index_tracker[q_type])] = {
                "Question": full_question,
                "Answer": answer
            }
            
            index_tracker[q_type] += 1
    
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(formatted_data, f, indent=2, ensure_ascii=False)
    
    print(f"Preprocessing complete. Data saved to {output_filename}")

def preprocess_squad(filename, output_filename):
    # ** no reasoning, weak data
    formatted_data = {}
    index_tracker = {}
    
    with open(filename, "r", encoding="utf-8") as f:
        squad_data = json.load(f)
    
    for article in squad_data["data"]:
        q_type = article["title"]
        
        if q_type not in formatted_data:
            formatted_data[q_type] = {}
            index_tracker[q_type] = 1
        
        for paragraph in article["paragraphs"]:
            # context = paragraph["context"]
            for qa in paragraph["qas"]:
                if not qa["answers"]:  # Skip questions with no answers
                    continue
                
                full_question = qa['question']
                answer = qa["answers"][0]["text"]
                
                formatted_data[q_type][str(index_tracker[q_type])] = {
                    "Question": full_question,
                    "Answer": answer
                }
                
                index_tracker[q_type] += 1
    
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(formatted_data, f, indent=2, ensure_ascii=False)
    
    print(f"Preprocessing complete. Data saved to {output_filename}")

# Run the function
# preprocess_gsm8k("output_data/gsm8k_preprocessed.json")
# preprocess_svamp("origin_data/SVAMP.json", "output_data/svamp_preprocessed.json")
# preprocess_asdiv("origin_data/ASDiv.xml", "output_data/asdiv_preprocessed.json")
# preprocess_boolq("origin_data/boolQ_dev.jsonl", "output_data/boolq_dev_preprocessed.json")
# preprocess_boolq("origin_data/boolQ_train.jsonl", "output_data/boolq_train_preprocessed.json")
# preprocess_squad("origin_data/SQuAD2.0_dev.json", "output_data/SQuAD2.0_dev_preprocessed.json")
# preprocess_squad("origin_data/SQuAD2.0_train.json", "output_data/SQuAD2.0_train_preprocessed.json")
