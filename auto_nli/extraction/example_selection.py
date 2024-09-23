import os
import spacy
import json
from copy import deepcopy
from tqdm import tqdm
import pandas as pd
import numpy as np
from joblib import Parallel, delayed
from auto_nli.extraction.config import SPACY_BATCH_SIZE, CPU_COUNT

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

    def check_sentences_completeness(self, sentences, sentence_parser):
        sentence_statuses = []
        batch_size = min(len(sentences), SPACY_BATCH_SIZE)
        for doc in sentence_parser.pipe(sentences, n_process=-1, batch_size=batch_size):
            sentence_statuses.append(
                any([token.pos_ in self.subject_tags for token in doc])
                and any([token.pos_ in self.predicate_tags for token in doc])
            )
        return sentence_statuses

    def find_chunk_complete_sentences(self, file_chunk, sentence_parser):
        first_sentences = []
        second_sentences = []
        examples = []
        file_ids = []
        for file in file_chunk:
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
        if sentence_parser is None:
            return examples
        first_sentences_status = self.check_sentences_completeness(first_sentences, sentence_parser)
        second_sentences_status = self.check_sentences_completeness(second_sentences, sentence_parser)
        valid_examples = []
        for ix, example in enumerate(examples):
            if first_sentences_status[ix] and second_sentences_status[ix]:
                example["id"] = file_ids[ix].split("/")[-1].replace(".npy", "")
                valid_examples.append(example)
        return valid_examples
    
    def deescape_xml_chars_from_text(self, text):
        return (text
            .replace("&quot;", '"')
            .replace("&apos;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&")
        )

    def run(self,file_paths, output_file):
        step = len(file_paths)//CPU_COUNT
        if (step > len(file_paths)) or (step == 0):
            file_paths_chunks = [file_paths]
        else:
            file_paths_chunks = [file_paths[i:i + step] for i in range(0, len(file_paths), step)]
        with open(output_file, "w") as f:
            print("Writing sentences to {output_file}")
            for file_chunk in tqdm(file_paths_chunks):
                valid_examples = self.find_chunk_complete_sentences(
                    file_chunk,
                    self.sentence_parser
                )
                for valid_example in valid_examples:
                    f.write(json.dumps(valid_example))
                    f.write("\n")
        df_examples = pd.read_json(output_file, lines=True)
        df_examples["sentence_1"] = df_examples["sentence_1"].apply(
            self.deescape_xml_chars_from_text
        )
        df_examples["sentence_2"] = df_examples["sentence_2"].apply(
            self.deescape_xml_chars_from_text
        )
        df_examples.drop_duplicates(subset=["sentence_1", "sentence_2"], inplace=True)
        df_examples.to_json(output_file, orient='records', lines=True)
