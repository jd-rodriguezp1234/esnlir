import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')

import os
import json
import pickle
import argparse
import xgboost as xgb

from auto_nli.model.baseline.dataset import Dataset
from auto_nli.model.baseline.utils import seed_everything
from auto_nli.model.evaluation.metric_generation import MetricGenerator

def write_split_result(output_folder, metrics):
    for path, df_result in metrics.items():
        saving_path = os.path.join(output_folder, f"{path}.csv")
        saving_folder = "/".join(saving_path.split("/")[:-1])
        if not os.path.exists(saving_folder):
            os.makedirs(saving_folder)
        df_result.to_csv(saving_path)

def evaluate_dataset(output_folder, dataset):
    for split in dataset.splits:
        if "test" in split:
            print(f"Evaluating split {split}")
            predicted_labels = model.predict(dataset.splits[split]["X"])
            true_labels = dataset.splits[split]["y"]
            datasets = dataset.splits[split]["dataset"]
            genres = dataset.splits[split]["genre"]
            domains = dataset.splits[split]["domain"]
            metric_generator = MetricGenerator(
                true_labels,
                predicted_labels,
                datasets,
                genres,
                domains,
                split,
                dataset.label_encoder.classes_
            )
            metrics = metric_generator.run()
            write_split_result(output_folder, metrics)

if __name__ == '__main__':
    print("Starting baseline training and evaluation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", help="Configuration file path")
    args = parser.parse_args()
    config_file = args.config_file
    with open(config_file, "r") as f:
        config = json.load(f)
    dataset_folder = config["dataset_folder"]
    output_folder = config["output_folder"]
    random_seed = config["random_seed"]
    max_samples = config.get("max_samples", None)
    xgboost_config = config["xgboost_config"]
    seed_everything(random_seed)

    dataset = Dataset(dataset_folder, max_samples)

    model = xgb.XGBClassifier(
        **xgboost_config
    )
    print("Training XGBOOST model")
    model.fit(
        dataset.splits["train"]["X"],
        dataset.splits["train"]["y"],
        eval_set=[(
            dataset.splits["val"]["X"],
            dataset.splits["val"]["y"]
        )]
    )
    evaluate_dataset(output_folder, dataset)
    model_file = os.path.join(output_folder, "model.pkl")
    with open(model_file, "wb") as f:
        pickle.dump(model, f)
