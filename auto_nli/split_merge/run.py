import json
import argparse
from auto_nli.split_merge.dataset_merger import DatasetMerger
from auto_nli.split_merge.utils import seed_everything

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", help="Configuration file path")
    args = parser.parse_args()
    config_file = args.config_file
    with open(config_file, "r") as f:
        config = json.load(f)
    datasets_folder = config["datasets_folder"]
    dataset_stats_file = config["dataset_stats_file"]
    output_folder = config["output_folder"]
    only_test = config["only_test"]
    random_seed = config["random_seed"]

    seed_everything(random_seed)

    dataset_merger = DatasetMerger(
        datasets_folder=datasets_folder,
        dataset_stats_file=dataset_stats_file,
        output_folder=output_folder,
        only_test=only_test
    )
    print(f"MERGING {len(dataset_merger.dataset_configs)} DATASETS")
    dataset_merger.run()
