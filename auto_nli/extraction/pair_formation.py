import os
import gc
import re
import json
import random
from sklearn.model_selection import train_test_split
import numpy as np

from typing import List, Dict, Any, Tuple
from auto_nli.extraction.utils import load_json
from unidecode import unidecode
from joblib import Parallel, delayed

from tqdm import tqdm

from auto_nli.extraction.config import NEUTRAL_PAIRS_PER_SENTENCE

class PairExtactor:
    def __init__(self, connectors, file_path, text_data, n_neighbors, strategies, ratio_neutral, sentence_parser, subject_tags, predicate_tags):
        self.connectors = connectors
        self.file_path = file_path
        self.text_data = text_data
        self.n_neighbors = n_neighbors
        self.strategies = strategies
        self.ratio_neutral = ratio_neutral
        
        
        self.sentence_parser = sentence_parser
        self.subject_tags = subject_tags
        self.predicate_tags = predicate_tags

        self.remove_incomplete_sentences = (
            (len(subject_tags) > 0)
            and (len(predicate_tags) > 0)
        )
    
    def list_used_positions(self, entailments: List[Dict[str, Any]]):
        """Finds entailment used position of sentences"""
        # Set search is O(1)
        used_positions = set()
        for entailment in entailments:
            sentence_1_coordinates = (
                entailment["sentence_1_paragraph"],
                entailment["sentence_1_position"]
            )
            sentence_2_coordinates = (
                entailment["sentence_2_paragraph"],
                entailment["sentence_2_position"]
            )
            used_positions.add(sentence_1_coordinates)
            used_positions.add(sentence_2_coordinates)
        
        return used_positions

    def find_unused_sentences(self, paragraphs: List, entailments: List[Dict[str, Any]]):
        """Returns a list of positions of sentences that are not used by any entailment pair"""
        used_positions = self.list_used_positions(entailments)
        unused_sentences = []
        for paragraph_index, paragraph in enumerate(paragraphs):
            for sentence_pos, sentence in enumerate(paragraph):
                if (paragraph_index, sentence_pos) not in used_positions:
                    unused_sentences.append({
                        "unused_sentence": sentence,
                        "unused_sentence_paragraph":  paragraph_index,
                        "unused_sentence_position":  sentence_pos
                    })
        return unused_sentences
    
    def pair_neutral_sentences(
        self,
        first_sentence_index: Dict[Tuple[int, int], str],
        second_sentence_index:  Dict[Tuple[int, int], str],
        strategy: str,
        revert_pairs: bool
    ):  # FIXME so many loops
        """Generates pairs of neutral sentences based on the indexes of the first and second sentences"""
        neutral_entailments = []

        for (first_paragraph, first_pos), first_sentence in first_sentence_index.items():
            second_candidates = [
                (second_paragraph, second_pos, second_sentence)
                for (second_paragraph, second_pos), second_sentence in second_sentence_index.items()
                if first_paragraph != second_paragraph
            ]
            n_candidates = len(second_candidates)
            n_selected = (
                min(NEUTRAL_PAIRS_PER_SENTENCE, n_candidates)
                if NEUTRAL_PAIRS_PER_SENTENCE > 0
                else n_candidates
            )
            if n_selected == 0:
                continue
            chosen_candidates = random.sample(
                second_candidates,
                k=n_selected
            )
            for second_paragraph, second_pos, second_sentence in chosen_candidates:
                if revert_pairs:
                    neutral_entailments.append({
                        "sentence_1": second_sentence,
                        "sentence_2": first_sentence,
                        "connector": None,
                        "connector_type": "Neutral",
                        "extraction_strategy": strategy,
                        "distance": None,
                        "sentence_1_paragraph": second_paragraph,
                        "sentence_1_position": second_pos,
                        "sentence_2_paragraph": first_paragraph,
                        "sentence_2_position": first_pos,
                    })
                else:
                    neutral_entailments.append({
                        "sentence_1": first_sentence,
                        "sentence_2": second_sentence,
                        "connector": None,
                        "connector_type": "Neutral",
                        "extraction_strategy": strategy,
                        "distance": None,
                        "sentence_1_paragraph": first_paragraph,
                        "sentence_1_position": first_pos,
                        "sentence_2_paragraph": second_paragraph,
                        "sentence_2_position": second_pos
                    })

        return neutral_entailments
    
    def deduplicate_neutral_entailments(self, neutral_entailments: List[Dict[str, Any]]):
        """Returns a unique entailments found in the input"""
        used_hashes = set()
        deduplicated_neutral_entailments = []
        for entailment in neutral_entailments:
            hash = (
                entailment["sentence_1_paragraph"],
                entailment["sentence_1_position"],
                entailment["sentence_2_paragraph"],
                entailment["sentence_2_position"],           
            )
            if hash not in used_hashes:
                deduplicated_neutral_entailments.append(entailment)
            else:
                used_hashes.add(hash)
        return deduplicated_neutral_entailments
    
    def make_sentence_position_inverted_index(
        self,
        entailments: List[Dict[str, Any]],
        text_key: str,
        paragraph_key: str,
        position_key: str
    ):
        """Generates a sentence paragraph position dictionary"""
        return {
            (ent[paragraph_key], ent[position_key]): ent[text_key]
            for ent in entailments
        }


    def make_neutral_entailments(
        self,
        entailments: List[Dict[str, Any]],
        unused_sentences: List[Dict[str, Any]]
    ):
        """Pairs sentences with other sentences to make neutral entailments"""
        neutral_entailments = []
        first_sentence_index = self.make_sentence_position_inverted_index(
            entailments,
            "sentence_1",
            "sentence_1_paragraph",
            "sentence_1_position"
        )
        second_sentence_index = self.make_sentence_position_inverted_index(
            entailments,
            "sentence_2",
            "sentence_2_paragraph",
            "sentence_2_position"
        )
        unused_sentence_index = self.make_sentence_position_inverted_index(
            unused_sentences,
            "unused_sentence",
            "unused_sentence_paragraph",
            "unused_sentence_position"
        )
        neutral_entailments = []
        max_both_random = -1
        for strategy in self.strategies:
            if strategy == "second_rand":
                current_neutral_entailments = self.pair_neutral_sentences(
                    first_sentence_index,
                    unused_sentence_index,
                    strategy,
                    False
                )
                second_rand_count = len(current_neutral_entailments)
                if  second_rand_count > max_both_random:
                    max_both_random = second_rand_count
            elif strategy == "first_rand":
                current_neutral_entailments = self.pair_neutral_sentences(
                    second_sentence_index,
                    unused_sentence_index,
                    strategy,
                    True
                )
                first_rand_count = len(current_neutral_entailments)
                if  first_rand_count > max_both_random:
                    max_both_random = first_rand_count
            elif strategy == "both_entailed":
                current_neutral_entailments = self.pair_neutral_sentences(
                    first_sentence_index,
                    second_sentence_index,
                    strategy,
                    False
                )
            elif strategy == "both_random":
                current_neutral_entailments = self.pair_neutral_sentences(
                    unused_sentence_index,
                    unused_sentence_index,
                    strategy,
                    False
                )
                both_random_count = len(current_neutral_entailments)
                if both_random_count > max_both_random:
                    current_neutral_entailments = random.sample(
                        current_neutral_entailments,
                        k=max_both_random
                    )
            neutral_entailments.extend(current_neutral_entailments)

        neutral_entailments = self.deduplicate_neutral_entailments(
            neutral_entailments
        )
        n_non_neutral = len(entailments)
        n_neutral = int(n_non_neutral * self.ratio_neutral)
        n_neutral = min(len(neutral_entailments), n_neutral)

        if n_neutral == 0:
            return []
        elif n_neutral == len(neutral_entailments):
            return neutral_entailments
        else:
            strategy_classes = [
                ent["extraction_strategy"] for ent in neutral_entailments
            ]
            try:  # FIXME bad code flow control
                neutral_entailments, _ = train_test_split(
                    neutral_entailments,
                    train_size=n_neutral / len(neutral_entailments),
                    stratify=strategy_classes
                )
            except:
                neutral_entailments = random.sample(
                    neutral_entailments,
                    n_neutral
                )
        return neutral_entailments


    def clean_sentence(self, sentence: str):
        """Removes sentence starting punctuation and non alphanumeric characters"""
        if len(sentence) == 0:
            return ""
        cleaned_sentence =  re.sub(
            r"\s+",
            " ",
            sentence.strip()
        ).replace(" ,", ",")

        cleaned_sentence = (
            cleaned_sentence[1:] if cleaned_sentence[0] == ","
            else cleaned_sentence
        )
        return cleaned_sentence
    
    def normalize_sentence(self, text):
        """Nomralizes sentence by lowering its first character and removing
        non-alpha starting characters"""
        text = text.strip()
        if text[0] == ",":
            text = text[1:]
            text = text.strip()
        text = text[0].lower() + text[1:]
        return text

    def find_entailments(
        self,
        paragraphs: List[list[str]]
    ):
        """Generates a list of example pairs of premise-hypothesis with metadata"""
        entailments = []
        for paragraph_index, paragraph in enumerate(paragraphs):
            normalized_paragraph = [
                self.clean_sentence(
                    unidecode(sentence).lower().strip()
                )
                for sentence in paragraph
            ]
            for sentence_pos, sentence in enumerate(normalized_paragraph):
                for connector_type, connector_texts in self.connectors.items():
                    for connector_text in connector_texts:
                        if sentence.startswith(connector_text):
                            min_neighbor_index = max(
                                sentence_pos - self.n_neighbors - 1,
                                0
                            )
                            clean_sentence_2 = self.clean_sentence(
                                paragraph[sentence_pos][len(connector_text):].strip()
                            )
                            if len(clean_sentence_2) == 0:
                                continue
                            for neighbor_index in range(sentence_pos - 1, min_neighbor_index, -1):
                                clean_sentence_1 = self.clean_sentence(paragraph[neighbor_index])
                                if len(clean_sentence_1) == 0:
                                    continue
                                entailments.append({
                                    "sentence_1": clean_sentence_1,
                                    "sentence_2": clean_sentence_2,
                                    "connector": connector_text,
                                    "connector_type": connector_type,
                                    "extraction_strategy": "linking_phrase",
                                    "distance": sentence_pos - neighbor_index,
                                    "sentence_1_paragraph": paragraph_index,
                                    "sentence_1_position": neighbor_index,
                                    "sentence_2_paragraph": paragraph_index,
                                    "sentence_2_position": sentence_pos
                                })

        unused_sentences = self.find_unused_sentences(
            paragraphs,
            entailments
        )

        # Downsample unused sentences to avoid memory leak
        # Up to 10 times the number of entailed sentences
        unused_sentences = random.sample(
            unused_sentences,
            k=min(10*len(entailments), len(unused_sentences))
        )

        neutral_entailments = self.make_neutral_entailments(
            entailments,
            unused_sentences
        )

        entailments.extend(neutral_entailments)

        for entailment in entailments:
            entailment["sentence_1"] = self.normalize_sentence(entailment["sentence_1"])
            entailment["sentence_2"] = self.normalize_sentence(entailment["sentence_2"])

        return entailments
    
    def check_sentence_completeness(self, sentence):
        has_subject = False
        has_predicate = False
        for token in self.sentence_parser(sentence):
            if token.pos_ in self.subject_tags:
                has_subject = True
            elif token.pos_ in self.predicate_tags:
                has_predicate = True
            
            if has_subject and has_predicate:
                return True
        return False

    def check_pair_completeness(self, pair):
        has_complete_sentences = (
            self.check_sentence_completeness(pair["sentence_1"])
            and self.check_sentence_completeness(pair["sentence_2"])
        )
        return has_complete_sentences

    def extract_entailments(self):
        """Finds sentence entailments in text and saves them to disk"""
        paragraphs = self.text_data.pop("text")
        entailments = self.find_entailments(
            paragraphs
        )
        if self.remove_incomplete_sentences:
            entailments = [
                entailment for entailment in entailments
                if self.check_pair_completeness(entailment)
            ]
        gc.collect()
        if len(entailments) == 0:
            return
        os.remove(self.file_path)
        if len(entailments) == 0:
            return
        np.save(self.file_path, entailments)
