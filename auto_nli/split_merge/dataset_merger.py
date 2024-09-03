import os
import pandas as pd
from tqdm import tqdm

from auto_nli.split_merge.config import SPLITS

class DatasetMerger:
    def __init__(self, datasets_folder: str, dataset_stats_file: str, output_folder: str, only_test: bool):
        self.datasets_folder = datasets_folder
        df_stats = pd.read_csv(dataset_stats_file, sep=";", encoding='utf-8')
        self.dataset_configs = df_stats[df_stats["can_be_used"]][[
            "dataset", "only_test", "genre", "domain"
        ]].to_dict(orient="records")
        for config in self.dataset_configs:
            config["read_path"] = os.path.join(datasets_folder, config["dataset"])
        self.output_folder = output_folder
        self.only_test = only_test

    def form_split(self, split: str):
        splits = [] 
        for config in tqdm(self.dataset_configs):
            if (split in ["train", "val"]) and (config["only_test"] == True):
                df_sub_dataset = pd.DataFrame()
            else:
                path = os.path.join(config["read_path"], f"{split}.jsonl")
                df_sub_dataset = pd.read_json(path, lines=True)
                df_sub_dataset["dataset"] = config["dataset"]
                df_sub_dataset["genre"] = config["genre"]
                df_sub_dataset["domain"] = config["domain"]
                df_sub_dataset["connector_type"] = df_sub_dataset["connector_type"].str.lower()
            splits.append(df_sub_dataset)
        return pd.concat(splits).sample(frac=1)
    
    def run(self):
        if not os.path.exists(self.output_folder):
            os.mkdir(self.output_folder)
        for split in tqdm(SPLITS):
            print(f"MERGING SPLIT {split}")
            df_split = self.form_split(split)
            split_save_path = os.path.join(self.output_folder, f"{split}.json")
            df_split.to_json(split_save_path, lines=True, orient="records")
