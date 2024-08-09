import os
import json
import time
import argparse

import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm
import spacy

from auto_nli.extraction.collection import Collector
from auto_nli.extraction.utils import seed_everything, load_json
from auto_nli.extraction.config import CPU_COUNT

def start_sentence_parser(sentence_parser_id):
    try:
        sentence_parser = spacy.load(
            sentence_parser_id
        )
    except:
        try:
            os.system(f"python -m spacy download {sentence_parser_id}")
            sentence_parser = spacy.load(
                sentence_parser_id
            )
        except:
            print("Invalid sentence parser, search for the correct language models in spacy")
    return sentence_parser

def check_sentences_completeness(sentences, sentence_parser, subject_tags, predicate_tags):
    sentence_statuses = []
    for doc in sentence_parser.pipe(sentences, n_process=-1, batch_size=len(sentences)):
        sentence_statuses.append(
            any([token.pos_ in subject_tags for token in doc])
            and any([token.pos_ in predicate_tags for token in doc])
        )
    return sentence_statuses

def find_chunk_complete_sentences(file_chunk, sentence_parser, subject_tags, predicate_tags):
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
    first_sentences_status = check_sentences_completeness(first_sentences, sentence_parser, subject_tags, predicate_tags)
    second_sentences_status = check_sentences_completeness(second_sentences, sentence_parser, subject_tags, predicate_tags)
    valid_examples = []
    for ix, example in enumerate(examples):
        if first_sentences_status[ix] and second_sentences_status[ix]:
            example["id"] = file_ids[ix].split("/")[-1].replace(".npy", "")
            valid_examples.append(example)
    return valid_examples

def select_complete_sentences(output_file, file_paths, sentence_parser, subject_tags, predicate_tags):
    step = len(file_paths)//CPU_COUNT
    if (step > len(file_paths)) or (step == 0):
        file_paths_chunks = [file_paths]
    else:
        file_paths_chunks = [file_paths[i:i + step] for i in range(0, len(file_paths), step)]
    with open(output_file, "w") as f:
        for file_chunk in tqdm(file_paths_chunks):
            valid_examples = find_chunk_complete_sentences(
                file_chunk,
                sentence_parser,
                subject_tags,
                predicate_tags
            )
            for valid_example in valid_examples:
                f.write(json.dumps(valid_example))
                f.write("\n")

if __name__ == '__main__':

    start = time.time()
    print("Starting premise-hypotheses pair collection")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", help="Configuration file path")
    args = parser.parse_args()
    config_file = args.config_file
    with open(config_file, "r") as f:
        config = json.load(f)
    random_seed = config.pop("random_seed")
    seed_everything(random_seed)

    sentence_parser = start_sentence_parser(config.pop("sentence_parser"))
    subject_tags = config.pop("subject_tags")
    predicate_tags = config.pop("predicate_tags")


    article_collector = Collector(
        **config
    )
    output_file = os.path.join(
        article_collector.collection_folder,
        article_collector.dump.split("/")[-1].split(".")[0] + ".jsonl"
    )
    file_paths = article_collector.run()
    print("Extracting complete sentences only")
    if sentence_parser is not None:
        select_complete_sentences(output_file, file_paths, sentence_parser, subject_tags, predicate_tags)
    end = time.time()
    print(f"WHOLE PROCESS DURATION: {end - start}")