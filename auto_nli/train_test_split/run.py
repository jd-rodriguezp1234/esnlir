import time
import json
import argparse
from auto_nli.train_test_split.utils import seed_everything
from auto_nli.train_test_split.splits_formation import TrainTestSplitter

if __name__ == '__main__':

    start = time.time()
    print("Starting premise-hypotheses pair collection")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", help="Configuration file path")
    args = parser.parse_args()
    config_file = args.config_file
    with open(config_file, "r") as f:
        config = json.load(f)
    examples_file = config["examples_file"]
    output_folder = config["output_folder"]
    train_balanced = config["train_balanced"]
    test_size = config["test_size"]
    val_size = config["val_size"]
    random_seed = config["random_seed"]

    seed_everything(random_seed)

    train_test_splitter = TrainTestSplitter(
        examples_file,
        output_folder,
        test_size,
        val_size,
        train_balanced
    )
    train_test_splitter.run()