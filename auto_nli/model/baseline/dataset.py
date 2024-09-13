"""Module to generate a BOW baseline"""
import os
import gc
import unidecode
import pandas as pd
from tqdm import tqdm
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from auto_nli.model.baseline.config import TOKENIZER

class Dataset:
    MIN_DF = 2
    def __init__(self, dataset_folder: str, max_samples: int):
        paths = [
            os.path.join(dataset_folder, dataset_file)
            for dataset_file in os.listdir(dataset_folder)
            if "json" in dataset_file
        ]
        print("Loading split train")
        train_dataset = pd.read_json(
            [path for path in paths if "train.json" in path][0],
            lines=True
        )
        train_dataset = self.downsample_dataset(train_dataset, max_samples)
        
        train_sentences, train_labels, self.bow_vectorizer, self.label_encoder = self.dataset_to_bow(
            train_dataset,
            None,
            None
        )
        self.splits = {
            "train": {
                "X": train_sentences,
                "y": train_labels,
                "dataset": train_dataset["dataset"].tolist(),
                "genre": train_dataset["genre"].tolist(),
                "domain": train_dataset["domain"].tolist()
            }
        }
        del train_dataset
        gc.collect()
        for path in paths:
            if "train.json" not in path:
                split = path.split("/")[-1].replace(".json", "")
                print(f"Loading split {split}")
                data = pd.read_json(path, lines=True)
                data = self.downsample_dataset(data, None)
                sentences, labels = self.dataset_to_bow(
                    data,
                    self.bow_vectorizer,
                    self.label_encoder
                )
                self.splits[split] = {
                        "X": sentences,
                        "y": labels,
                        "dataset": data["dataset"].tolist(),
                        "genre": data["genre"].tolist(),
                        "domain": data["domain"].tolist()
                }
                gc.collect()

    def downsample_dataset(self, data, max_samples: int):
        if max_samples is not None:
            if max_samples <= len(data):
                data["connector_type__dataset"] = data["connector_type"] + " " + data["dataset"]
                data, _ = train_test_split(
                    data,
                    train_size=max_samples,
                    stratify=data["connector_type__dataset"]
                )
                gc.collect()
        return data

    def preprocess_document(self, doc_text: str) -> list[str]:
        # Normalize tokens
        normalized_text = unidecode.unidecode(doc_text).lower()

        # Tokenize without empty words or punctuation
        tokens = TOKENIZER.tokenize(normalized_text)
        
        sentences = " ".join(tokens)

        return sentences
    
    def dataset_to_bow(self, dataset, bow_vectorizer, label_encoder):
        dataset_sentences = [
            f'{pair["sentence_1"]} {pair["sentence_2"]}'
            for pair in dataset.to_dict(orient="records")
        ]
        dataset_labels = dataset["connector_type"].tolist()
        dataset_sentences = [
            self.preprocess_document(pair)
            for pair in tqdm(dataset_sentences)
        ]
        
        if bow_vectorizer is None:
            bow_vectorizer = CountVectorizer(min_df=self.MIN_DF)
            bow_vectorizer.fit(dataset_sentences)
            dataset_sentences = bow_vectorizer.transform(dataset_sentences)
            
            label_encoder = LabelEncoder()
            label_encoder.fit(dataset_labels)
            dataset_labels = label_encoder.transform(dataset_labels)
            return dataset_sentences, dataset_labels, bow_vectorizer, label_encoder
        
        dataset_sentences = bow_vectorizer.transform(dataset_sentences)
        dataset_labels = label_encoder.transform(dataset_labels)

        return dataset_sentences, dataset_labels