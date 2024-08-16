import os
import json
import random
from typing import Union
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import GroupShuffleSplit

class TrainTestSplitter:
    def __init__(
            self,
            examples_file: str,
            output_folder: str,
            test_size: Union[int, float],
            val_size: float,
            train_balanced: bool
    ):
        self.examples_file = examples_file
        self.output_folder = output_folder
        self.test_size = test_size
        self.val_portion = val_size
        self.train_balanced = train_balanced

        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)

    def load_pairs(self):
        print("Loading pairs")
        with open(self.examples_file, "r") as f:
            return [json.loads(pair) for pair in tqdm(f)]
        
    def find_class_count(self, pairs):
        print("Finding class count")
        general_connector_types = {}
        for pair in tqdm(pairs):
            general_connector_type = pair["connector_type"]
            if general_connector_type in general_connector_types:
                general_connector_types[general_connector_type] += 1
            else:
                general_connector_types[general_connector_type] = 1
        return general_connector_types
    
    def check_pair_in_low_class_article(self, pair, lower_class_articles):
        return pair["id"] in lower_class_articles

    def extract_maximum_balanced_dataset(self, pairs, connector_types):
        classes_order = sorted(
            list(connector_types.items()),
            key=lambda x: x[1]
        )
        lowest_class = classes_order[0][0]
        
        lower_class_article_ids = set([
            pair["id"] for pair in pairs
            if pair["connector_type"] == lowest_class
        ])
        lower_article_pairs = [
            pair for pair in tqdm(pairs)
            if self.check_pair_in_low_class_article(pair, lower_class_article_ids)
        ]
        selected_pairs = [
            pair for pair in lower_article_pairs
            if pair["connector_type"] == lowest_class
        ]
        smallest_class_size = len(selected_pairs)

        for higher_class, _ in classes_order[1:]:
            inclass_lower_article_pairs = [
                pair for pair in tqdm(lower_article_pairs)
                if pair["connector_type"] == higher_class
            ]
            n_samples = min(smallest_class_size, len(inclass_lower_article_pairs))
            randomly_selected_class_pairs = random.sample(
                inclass_lower_article_pairs,
                k=n_samples
            )
            if n_samples < smallest_class_size:
                other_article_pairs = [
                    pair for pair in pairs
                    if (pair["id"] not in lower_class_article_ids)
                    and (pair["connector_type"] == higher_class)
                ]
                other_selected_class_pairs = random.sample(
                    other_article_pairs,
                    k=smallest_class_size - len(randomly_selected_class_pairs)
                )
                randomly_selected_class_pairs.extend(
                    other_selected_class_pairs
                )
            selected_pairs.extend(randomly_selected_class_pairs)
        return selected_pairs
    
    def extract_pair_articles(self, pairs):
        return set([pair["id"] for pair in tqdm(pairs)])

    def pair_train_test_split(
        self,
        all_pairs,
        balanced_pairs
    ):
        dataset_size = len(all_pairs)
        test_length = (
            int(dataset_size * self.test_size)
            if self.test_size < 1
            else int(self.test_size)
        )
        smallest_class_size = min(
            self.find_class_count(balanced_pairs).values()
        )
        minimal_balanced_size = smallest_class_size * 4
        if  minimal_balanced_size < test_length:
            raise ValueError("There are not enough samples to choose the selected test portion "
                + f"as the lowest class has {smallest_class_size} pairs. "
                + f"Please rerun the script with a test size lower than {minimal_balanced_size}")
        else:
            df_balanced_pairs = pd.DataFrame(balanced_pairs)

            print(df_balanced_pairs["connector_type"].value_counts())

            train_inds, test_val_inds = next(
                GroupShuffleSplit(
                    test_size=self.test_size,
                    n_splits=2,
                ).split(df_balanced_pairs, groups=df_balanced_pairs["id"])
            )

            X_train = df_balanced_pairs.iloc[train_inds]
            X_test_val = df_balanced_pairs.iloc[test_val_inds]

            test_inds, val_inds = next(
                GroupShuffleSplit(
                    test_size=self.val_portion,
                    n_splits=2,
                ).split(X_test_val, groups=X_test_val["id"])
            )

            X_val = X_test_val.iloc[val_inds]
            X_test = X_test_val.iloc[test_inds]

            X_train = X_train.to_dict(orient="records")
            X_val = X_val.to_dict(orient="records")
            X_test = X_test.to_dict(orient="records")

            X_train = self.extract_maximum_balanced_dataset(
                X_train,
                self.find_class_count(X_train)
            )
            X_val = self.extract_maximum_balanced_dataset(
                X_val,
                self.find_class_count(X_val)
            )
            X_test = self.extract_maximum_balanced_dataset(
                X_test,
                self.find_class_count(X_test)
            )

            test_articles = self.extract_pair_articles(X_test)
            val_articles = self.extract_pair_articles(X_val)
            train_articles = (
                self.extract_pair_articles(X_train)
                - (test_articles | val_articles)
            )
            X_train = [
                pair for pair in tqdm(all_pairs)
                if pair["id"]
                in train_articles
            ]
            if self.train_balanced:
                train_connector_counts = self.find_class_count(X_train)
                X_train = self.extract_maximum_balanced_dataset(
                    X_train,
                    train_connector_counts
                )
            
            return X_train, X_test, X_val
        
    def write_dataset(self, split_data, split_type):
        print(f"Saving {split_type} split")
        saving_path = os.path.join(self.output_folder, f"{split_type}.jsonl")
        with open(saving_path, "w") as f:
            for example in tqdm(split_data):
                f.write(json.dumps(example))
                f.write("\n")
    
    def run(self):
        pairs = self.load_pairs()
        class_count = self.find_class_count(pairs)
        maximum_balanced_dataset = self.extract_maximum_balanced_dataset(
            pairs,
            class_count
        )
        X_train, X_test, X_val = self.pair_train_test_split(
            pairs,
            maximum_balanced_dataset       
        )
        self.write_dataset(X_train, "train")
        self.write_dataset(X_val, "val")
        self.write_dataset(X_test, "test")
        print(f"Train length: {len(X_train)}")
        print(f"Val length: {len(X_val)}")
        print(f"Test length: {len(X_test)}")
        return X_train, X_test, X_val
