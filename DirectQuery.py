import openai
import re, os, sys
from datetime import datetime
import json
import csv
import pickle
import logging
from tqdm import tqdm
from dataloader import DatasetLoader

# make sure your openai==0.28

# Set API....
config_file = "api.json"

with open(config_file, "r") as file:
    config = json.load(file)
    openai.api_key = config.get("api_key")  # Use .get() to avoid errors if the key is missing




#TODO: set your dataset path here. (you can chooose how much to load....)
dataset_loader = DatasetLoader('datasets/boolq_train.json', limit=50)
# dataset_loader = DatasetLoader(filepath, limit=100)

current_path = os.getcwd() + "/results/"
current_time = datetime.now().strftime("%Y-%m-%d %H-%M-%S")





Answer_Format_Example = """
Example1 

Q: Where is Australia located on Earth?
A: Australia is in the Southern Hemisphere, southeast of Asia, between the Indian and Pacific Oceans.

Example2
Q: How does the tilt of the Earth affect seasons?
A: Earth's 23.5° axial tilt causes different hemispheres to receive varying amounts of sunlight throughout the year, resulting in opposite seasons between the Northern and Southern Hemispheres.

"""

def get_knowledge_answers(question, model="gpt-4o-mini", few_shot_example=None):

    try:
        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a answering assistant to provide the concise answers to a question based on your knowledge. "},
                {"role": "user", "content": "Given a question:" + question + "Please give response follow the format as in the example: "+ few_shot_example + "."}
                # {"role": "user", "content": "Given a question:" + question + ", Count the number of people on both sides of the river at each step in this taks. The task is" +task + "Please give response by learning from the example structures, but do not limit to this strcuture, you should reflect the real structure stem from the questions:"+ few_shot_example + "."}
            ]
        )
        return response['choices'][0]['message']['content']
    except Exception as e:
        return str(e)
    


Knowledge_Format_Example = """
Example1

Question: If it is currently summer in Australia, what season is it in Canada?
Expected Response (For required knowledge): 
1. Where is Australia located on Earth?
2. Where is Canada located on Earth?
3. What is the geographical relationship between Australia and Canada?
4. How does the tilt of the Earth affect seasons?


Example2

Question: If a lunar eclipse is occurring at midnight on the vernal equinox in Greenwich, England, what date and time is it in Tokyo, Japan, is the eclipse visible there, and what season is it in Sydney, Australia?
Expected Response (For required knowledge): 
1. What is the time difference between Greenwich, England (GMT), and Tokyo, Japan?
2. When it's midnight on the vernal equinox in Greenwich, what is the local date and time in Tokyo?
3. Is a lunar eclipse visible from Tokyo at that specific date and time?
4. What is the significance of the vernal equinox in terms of seasons?
5. How do seasons differ between the Northern and Southern Hemispheres?
6. What season is it in Sydney, Australia, during the vernal equinox?
7. What is the geographical location of Sydney, Australia, in relation to hemispheres?
8. How does Earth's tilt and orbit affect the occurrence of seasons?
9. What are the conditions required for a lunar eclipse to be visible from a particular location?
10. Does the International Date Line affect the date when moving from Greenwich to Tokyo?
"""

def get_knowledge_points(question, model="gpt-4o-mini", few_shot_example=None):
    """Get the knowledge points (step1)

    Args:
        question (_type_): _description_
        model (str, optional): _description_. Defaults to "gpt-4o-mini".
        few_shot_example (_type_, optional): _description_. Defaults to None.

    Returns:
        string: content of the response
    """
    try:
        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant to do the following: Given a question, you should reflect and come up with the sufficient knowledges that you need to solve this question. Two standards: sufficient and concise. And you should response with numbered points."},
                {"role": "user", "content": "Given a question:" + question + "Please give response by learning the format from the example:"+ few_shot_example + "."}
                # {"role": "user", "content": "Given a question:" + question + ", Count the number of people on both sides of the river at each step in this taks. The task is" +task + "Please give response by learning from the example structures, but do not limit to this strcuture, you should reflect the real structure stem from the questions:"+ few_shot_example + "."}
            ]
        )
        return response['choices'][0]['message']['content']
    except Exception as e:
        return str(e)


def extract_structure(response: str) -> str:
    # find the 'Structure' part
    structure_match = re.search(r'Structure: \{[^\}]*\}', response)
    
    if structure_match:
        # Extract the structure and format it
        structure = structure_match.group(0)
        # You can optionally rename or replace parts if necessary
        structure = structure.replace("NodeResult", "NodeRawResult")  # Adjust NodeResult to NodeRawResult as required
        return f'{structure}'
    else:
        return "No structure found in response."


def extract_content(response: str) -> dict:
    # Extract the 'Node' and 'Edge' sections from the response
    content = {}
    
    # Extract 'Node' section
    node_match = re.search(r'Node:\s*\{[\s\S]*?\}', response)
    if node_match:
        node_content = node_match.group(0)
        content['Node'] = node_content
    else:
        content['Node'] = "No Node found in response."
    
    # Extract 'Edge' section
    edge_match = re.search(r'Edge:\s*\{[\s\S]*?\}', response)
    if edge_match:
        edge_content = edge_match.group(0)
        content['Edge'] = edge_content
    else:
        content['Edge'] = "No Edge found in response."
    
    return content


Reason_Path_Example = """

Example1

Question: 
If it is currently summer in Australia, what season is it in Canada?

Dict: 
Edeg0: Where is Australia located on Earth?, Node0: Australia in the Southern Hemisphere.;\nEdge1:Where is Canada located on Earth?, Node1: Canada is located in the Northern Hemisphere.;\nEdge2: What is the geographical relationship between Australia and Canada?, Node2: Australia and Canada are in the opposite hemisphere.;\nEdge3: How does the tilt of the Earth affect seasons?, Node3: Opposite hemispheres experience opposite seasons beacuse of the Earth's tilt

You should reason first, and then get the final edge, which is a conclusion sentence: In this example E.g., It is summer in Canada. Then there should be an added: ResultNode and ResultEdge as: [Node xxx, NodeResult, ResultEdge], replace xxx with actual number.

An example output: 
Structure: {[NodeRaw, Node0, Edge0], [NodeRaw, Node1, Edge1], [Node0, Node2, Edge2], [Node1, Node2, Edge2], [Node2, Node3, Edge3], [Node3, NodeResult, ResultEdge]}; ResultEdge: It is summer in Canada.

"""



def dict_to_qa_string(qa_dict):
    """
    Converts a dictionary into a string with each key-value pair formatted as 'Q: xxx, A: xxxx;'.
    
    Parameters:
    - qa_dict (dict): The dictionary containing questions as keys and answers as values.
    
    Returns:
    - str: A formatted string representing the Q&A pairs.
    """
    qa_strings = []
    count = 0
    for question, answer in qa_dict.items():
        qa_strings.append(f"Edge{count}: {question}, Node{count}: {answer};")
        count += 1
    return '\n'.join(qa_strings)


def extract_structure_and_info(input_string):
    """
    Extracts the 'Structure' section and the 'ResultEdge:' or 'EdgeResult:' information from the input string.
    The function handles different variations of the markers, such as 'ResultEdge', 'EdgeResult', and any casing.
    
    Parameters:
    - input_string (str): The input string containing the Structure and ResultEdge/EdgeResult sections.
    
    Returns:
    - structure_str (str): The extracted 'Structure: {...}' section.
    - info_str (str): The extracted 'ResultEdge: ...' or 'EdgeResult: ...' line.
    """
    structure_str = ''
    info_str = ''
    
    input_string = input_string.replace("\n", "")

    # Regex to extract 'Structure: {...}'
    structure_pattern = re.compile(r'Structure:\s*\{[^}]+\}', re.IGNORECASE | re.DOTALL)
    structure_match = structure_pattern.search(input_string)
    if structure_match:
        structure_str = structure_match.group(0).strip()
    else:
        print("Structure not found in the input string.")
    
    # Regex to extract 'ResultEdge:' or 'EdgeResult:', case-insensitive
    edge_pattern = re.compile(r'\b(?:EdgeResult|ResultEdge):\s*(.*?)(?:\n|\.|$)', re.IGNORECASE)
    edge_match = edge_pattern.search(input_string)
    if edge_match:
        extracted_content = edge_match.group(1).strip()
        # Standardize the marker to 'EdgeResult:'
        info_str = f"EdgeResult: {extracted_content}"
    else:
        print("ResultEdge/EdgeResult not found in the input string.")
    
    return structure_str, info_str

def get_reasoning_structure(dict_i, question, model="gpt-4o-mini"):
    string_q_a = dict_to_qa_string(dict_i)
    # print(string_q_a)

    try:
        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a reasoning assistant, you will see some Edge-Node pairs, which stands for the Q-A pairs, try to find a reasoning path based on these Q-A pairs that solves the question, your response should follow a format. "},
                {"role": "user", "content": "Given a question:" + question + "Please learn how it is reasoned from the example: "+ Reason_Path_Example + ". Now give the reasoning path for " +string_q_a}
                # {"role": "user", "content": "Given a question:" + question + ", Count the number of people on both sides of the river at each step in this taks. The task is" +task + "Please give response by learning from the example structures, but do not limit to this strcuture, you should reflect the real structure stem from the questions:"+ few_shot_example + "."}
            ]
        )
        reasoning_structure_raw = response['choices'][0]['message']['content']
        
        return reasoning_structure_raw, string_q_a
    except Exception as e:
        return str(e)





def extract_questions(text):
    """
    Extracts numbered questions from the given text and returns them as a list.
    """
    # Regular expression pattern to match numbered lines (e.g., "1. Question text")
    pattern = r'^\d+\.\s*(.*)'
    # Find all matches in the text
    matches = re.findall(pattern, text, re.MULTILINE)
    return matches

def add_qa_to_dict(qa_dict, qa_string):
    """
    Extracts the question and answer from a string and adds them to the provided dictionary.

    Parameters:
    qa_dict (dict): The dictionary to update.
    qa_string (str): The string containing 'Q: ' and 'A: ' prefixed lines.

    Returns:
    dict: The updated dictionary with the new question and answer.
    """
    # Initialize variables to hold the question and answer
    question = ''
    answer = ''

    # Split the input string into lines
    lines = qa_string.strip().split('\n')

    # Iterate over each line to find the question and answer
    for line in lines:
        if line.startswith('Q:'):
            question = line[2:].strip()
        elif line.startswith('A:'):
            answer = line[2:].strip()

    # If both question and answer were found, add them to the dictionary
    if question and answer:
        qa_dict[question] = answer

    return qa_dict


def save_into_file(file_path, structure_str, info_str, string_q_a, response_str, id):
    """
    Saves the structure_str and info_str into a CSV file with an additional 'id' column.
    
    Parameters:
    - file_path (str): The path to the CSV file.
    - structure_str (str): The extracted Structure string.
    - info_str (str): The extracted Edge and Node information.
    - id (str): A unique identifier for the row (e.g., input string or an ID).
    
    Returns:
    - None
    """
    # Define the field names, with 'id' as the first column
    fieldnames = ['id', 'structure_str', 'info_str', 'string_q_a','response_str']
    
    # Check if the file already exists to determine if the header should be written
    file_exists = os.path.isfile(file_path)
    
    # Open the CSV file in append mode to add new rows without overwriting existing data
    with open(file_path, mode='a', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        # Write the header only if the file does not exist
        if not file_exists:
            writer.writeheader()
        
        # Write the row with the provided data
        writer.writerow({
            'id': id,
            'structure_str': structure_str,
            'info_str': info_str,
            'string_q_a': string_q_a,
            'response_str': response_str
        })
    
    # Optional: Print to console for verification
    # print("Data saved to CSV:")
    # print(f"ID: {id}")
    # print("Structure String:", structure_str)
    # print("Info String:", info_str)
    print("-" * 50)


def save_into_pkl_file(file_path, structure_str, info_str, string_q_a, response_str, id):
    """
    Saves the structure_str, info_str, and response_str into a pickle (.pkl) file with an additional 'id' field.
    
    Parameters:
    - file_path (str): The path to the pickle file.
    - structure_str (str): The extracted Structure string.
    - info_str (str): The extracted Edge and Node information.
    - response_str (str): The response string associated with the data.
    - id (str): A unique identifier for the entry (e.g., input string or an ID).
    
    Returns:
    - None
    """
    # Define the data entry as a dictionary
    data_entry = {
        'id': id,
        'structure_str': structure_str,
        'info_str': info_str,
        'string_q_a': string_q_a,
        'response_str': response_str
    }
    
    # Check if the pickle file already exists
    if os.path.isfile(file_path):
        # If it exists, load the existing data
        with open(file_path, 'rb') as pkl_file:
            try:
                data_list = pickle.load(pkl_file)
                if not isinstance(data_list, list):
                    print(f"Warning: Existing pickle file {file_path} does not contain a list. Overwriting with a new list.")
                    data_list = []
            except EOFError:
                # If the file is empty, start with an empty list
                data_list = []
    else:
        # If the file does not exist, start with an empty list
        data_list = []
    
    # Append the new data entry
    data_list.append(data_entry)
    
    # Save the updated data list back to the pickle file
    with open(file_path, 'wb') as pkl_file:
        pickle.dump(data_list, pkl_file)
    
    # Optional: Print to console for verification
    # print("Data saved to Pickle File:")
    # print(f"ID: {id}")
    # print("Structure String:", structure_str)
    # print("Info String:", info_str)
    # print("Response String:", response_str)
    print("-" * 50)

def extract_edge_result(info_str):
    """
    Extracts the substring that starts with 'EdgeResult:', 'ResultEdge:', or their case-insensitive variations,
    and ends based on specific conditions:
    
    1. If there is a newline '\n' after the marker, extract up to the '\n'.
    2. If there is no '\n', but there is a period '.', extract up to the '.'.
    3. If neither '\n' nor '.' is found, extract till the end of the string.
    
    Parameters:
    - info_str (str): The input string containing various Edge and Node information.
    
    Returns:
    - edge_result (str): The extracted substring starting with 'EdgeResult:' or 'ResultEdge:' and ending based on the conditions.
                          Returns an empty string if the marker is not found.
    """
    # Define a regex pattern to match 'EdgeResult:' or 'ResultEdge:', case-insensitive
    pattern = re.compile(r'\b(?:EdgeResult|ResultEdge):\s*(.*?)(?:\n|\.|$)', re.IGNORECASE)
    
    # Search for the pattern in the input string
    match = pattern.search(info_str)
    
    if not match:
        # Marker not found; return an empty string
        return ""
    
    # Extract the content captured by the regex
    extracted_content = match.group(1).strip()
    
    # Determine which marker was matched to standardize the output as 'EdgeResult: ...'
    marker_match = re.match(r'\b(EdgeResult|ResultEdge):', info_str[match.start():], re.IGNORECASE)
    if marker_match:
        standardized_marker = "EdgeResult:"
    else:
        standardized_marker = "EdgeResult:"
    
    # Reconstruct the full 'EdgeResult:' string
    edge_result = f"{standardized_marker} {extracted_content}"
    
    return edge_result



logging.basicConfig(
    filename='error.log',             # Log file name
    filemode='a',                     # Append mode
    format='%(asctime)s - %(levelname)s - %(message)s',  # Log format
    level=logging.ERROR               # Log level
)





for question in dataset_loader:
    try:
    
        # print(f"Type: {question['type']}")
        # print(f"ID: {question['id']}")
        # print(f"Q: {question['Question']}")
        # print(f"A: {question['Answer']}")
        # print('---')  # Separator for readability

        selected_q = question['Question']
        q_id = question["id"]
        # print(f"-----questions asked:{selected_q}")

        question_length = 10

        struc_collector = []
        raw_response = []

        # combine_root = os.path.join(current_path, current_time, str(question['id']))

        # if not os.path.exists(combine_root):
        #     os.makedirs(combine_root)

        # few_shot_example = get_few_shot()

        # Ask for multiple times and collect the results
        for i in tqdm(range(question_length)):
            try:
                knowledges = get_knowledge_points(selected_q, few_shot_example=Knowledge_Format_Example)
                print(knowledges)

                question_answer_set = {}
                knowledges_list = extract_questions(knowledges)
                # a bunch of questions and get answers one by one: 
                for knowledge_q in knowledges_list: 
                    answers_q = get_knowledge_answers(knowledge_q, few_shot_example=Answer_Format_Example)
                    question_answer_set = add_qa_to_dict(qa_dict=question_answer_set, qa_string=answers_q)
                
                # print("......question_answer_set.....")
                # print(question_answer_set)
                # this question is the real question:
                reasoning_structure_raw, string_q_a = get_reasoning_structure(dict_i=question_answer_set, question=selected_q, model='gpt-4o-mini')

                structure_str, response_str = extract_structure_and_info(reasoning_structure_raw)

                # response_str = extract_edge_result(info_str=info_str)
                info_str = ""

                print(response_str)

                #TODO: un-comment if you wanna save the collected responses.

                # base_path = "results/"
                # save_into_file(file_path= base_path + "save.csv", structure_str=structure_str, info_str=info_str, string_q_a=string_q_a,response_str=response_str, id=str(q_id)+"_"+str(i))
                # save_into_pkl_file(file_path= base_path +"save.pkl", structure_str=structure_str, info_str=info_str, string_q_a=string_q_a, response_str=response_str, id=str(q_id)+"_"+str(i))

            except Exception as inner_e:
                continue
        
    except Exception as e:
        continue


