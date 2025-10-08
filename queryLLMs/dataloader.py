import json
import random
from collections import defaultdict

class DatasetLoader:
    def __init__(self, filepath, limit=None, seed=42):
        # Load the dataset from the file
        with open(filepath, 'r') as file:
            self.data = json.load(file)
        
        # Organize questions by type
        questions_by_type = defaultdict(list)
        for question_type, questions in self.data.items():
            for q_id, q_info in questions.items():
                questions_by_type[question_type].append({
                    'type': question_type,  # Preserve type in data structure
                    'id': q_id,
                    'Question': q_info['Question'],
                    'Answer': q_info['Answer']
                })
        
        # Flatten and sample proportionally
        all_questions = [q for questions in questions_by_type.values() for q in questions]
        random.seed(seed)
        
        if limit is not None and limit < len(all_questions):
            sampled_questions = []
            total_questions = sum(len(qs) for qs in questions_by_type.values())
            for q_type, q_list in questions_by_type.items():
                type_limit = max(1, round((len(q_list) / total_questions) * limit))
                sampled_questions.extend(random.sample(q_list, min(type_limit, len(q_list))))
            
            # Adjust in case of rounding errors
            if len(sampled_questions) > limit:
                sampled_questions = random.sample(sampled_questions, limit)
        else:
            sampled_questions = all_questions
        
        self.questions_list = sampled_questions

        # Initialize the counter
        self.current_index = 0

    def __iter__(self):
        # Return the iterator object itself
        return self

    def __next__(self):
        if self.current_index < len(self.questions_list):
            question = self.questions_list[self.current_index]
            self.current_index += 1
            return question
        else:
            raise StopIteration
