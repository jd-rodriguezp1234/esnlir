import os
import json
import time
import argparse

import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')

from auto_nli.extraction.collection import Collector
from auto_nli.extraction.utils import seed_everything
from auto_nli.extraction.example_selection import ExampleSelector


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

    subject_tags = config.pop("subject_tags")
    predicate_tags = config.pop("predicate_tags")
    sentence_parser_id = config.pop("sentence_parser")


    article_collector = Collector(
        **config
    )
    output_file = os.path.join(
        article_collector.collection_folder,
        article_collector.dump.split("/")[-1].split(".")[0] + ".jsonl"
    )
    file_paths = article_collector.run()
    print("Extracting complete sentences only")

    example_selector = ExampleSelector(
        sentence_parser_id,
        subject_tags,
        predicate_tags
    )

    example_selector.run(file_paths, output_file)

    end = time.time()
    print(f"WHOLE PROCESS DURATION: {end - start}")
