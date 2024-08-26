import os
import spacy
import json
from copy import deepcopy
from tqdm import tqdm
import numpy as np
from joblib import Parallel, delayed

class ExampleSelector:
    def __init__(self, sentence_parser_id: str, subject_tags: list[str], predicate_tags: list[str]):
        
        self.subject_tags = deepcopy(subject_tags)
        self.predicate_tags = deepcopy(predicate_tags)
        try:
            self.sentence_parser = spacy.load(
                sentence_parser_id
            )
        except:
            try:
                os.system(f"python -m spacy download {sentence_parser_id}")
                self.sentence_parser = spacy.load(
                    sentence_parser_id
                )
            except:
                self.sentence_parser = None
                print("Invalid sentence parser, using all sentences")

    def check_sentence_completeness(self, sentence):
        has_subject = False
        has_predicate = False
        for token in list(self.sentence_parser(sentence)):
            if token.pos_ in self.subject_tags:
                has_subject = True
            elif token.pos_ in self.predicate_tags:
                has_predicate = True
            
            if has_subject and has_predicate:
                return True
        return False
    
    def check_sentences_completeness(self, sentences):
        return [
            self.check_sentence_completeness(sentence)
            for sentence in sentences
        ]

    def find_complete_sentences(self, file):
        first_sentences = []
        second_sentences = []
        examples = []
        file_ids = []

        file_pairs = np.load(file, allow_pickle=True)
        os.remove(file)
        examples.extend(file_pairs)
        first_sentences.extend([
            example["sentence_1"] for example in file_pairs
        ])
        second_sentences.extend([
            example["sentence_2"] for example in file_pairs
        ])
        file_ids.extend([file for _ in range(len(file_pairs))])
        if self.sentence_parser is None:
            return examples
        first_sentences_are_complete = self.check_sentences_completeness(first_sentences)
        second_sentences_are_complete = self.check_sentences_completeness(second_sentences)
        valid_examples = []
        for ix, example in enumerate(examples):
            if first_sentences_are_complete[ix] and second_sentences_are_complete[ix]:
                example["id"] = file_ids[ix].split("/")[-1].replace(".npy", "")
                valid_examples.append(example)
        return valid_examples

    def run(self, file_paths: list[str], output_file: str):
        with open(output_file, "w") as f:
            print("Selecting complete sentences")
            file_examples = Parallel(n_jobs=1, verbose=10, return_as="generator")( # FIXME HAS TO BE LINEAR UNTIL SPACY FIXES CYTHON ERROR
                delayed(self.find_complete_sentences)(file_path)
                for file_path in file_paths
            )
            print(f"Writing examples to {output_file}")
            for valid_examples in tqdm(file_examples):
                for valid_example in valid_examples:
                    f.write(json.dumps(valid_example))
                    f.write("\n")
