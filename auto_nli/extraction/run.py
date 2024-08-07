import json
import time
import argparse

import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')

from auto_nli.extraction.collection import Collector
from auto_nli.extraction.utils import seed_everything, load_json


if __name__ == '__main__':

    start = time.time()
    print("Starting premise-hypotheses pair collection")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", help="Configuration file path")
    args = parser.parse_args()
    config_file = args.config_file
    print(config_file)
    with open(config_file, "r") as f:
        config = json.load(f)
    random_seed = config.pop("random_seed")
    seed_everything(random_seed)

    article_collector = Collector(
        **config
    )

    article_collector.run()
    end = time.time()
    print(f"WHOLE PROCESS DURATION: {end - start}")