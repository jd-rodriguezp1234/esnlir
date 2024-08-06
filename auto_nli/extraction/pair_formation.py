import os
import gc
import re
import json
import random
from sklearn.model_selection import train_test_split

from typing import List, Dict, Any, Tuple
from test_nil_mini.extraction.utils import load_json
from unidecode import unidecode
from joblib import Parallel, delayed

from tqdm import tqdm

from test_nil_mini.extraction.config import NEUTRAL_PAIRS_PER_SENTENCE, RANDOM_SEED

def list_used_positions(entailments: List[Dict[str, Any]]):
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


def find_unused_sentences(paragraphs: List, entailments: List[Dict[str, Any]]):
    used_positions = list_used_positions(entailments)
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

def make_sentence_position_inverted_index(
    entailments: List[Dict[str, Any]],
    text_key: str,
    paragraph_key: str,
    position_key: str
):
    return {
        (ent[paragraph_key], ent[position_key]): ent[text_key]
        for ent in entailments
    }

def pair_neutral_sentences(
    first_sentence_index: Dict[Tuple[int, int], str],
    second_sentence_index:  Dict[Tuple[int, int], str],
    strategy: str,
    revert_pairs: bool
):  # FIXME so many loops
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
                    "connector_type": strategy,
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
                    "connector_type": strategy,
                    "distance": None,
                    "sentence_1_paragraph": first_paragraph,
                    "sentence_1_position": first_pos,
                    "sentence_2_paragraph": second_paragraph,
                    "sentence_2_position": second_pos
                })

    return neutral_entailments

def deduplicate_neutral_entailments(neutral_entailments: List[Dict[str, Any]]):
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

def make_neutral_entailments(
    entailments: List[Dict[str, Any]],
    unused_sentences: List[Dict[str, Any]],
    strategies: List[str],
    ratio_neutral: float
):
    neutral_entailments = []
    first_sentence_index = make_sentence_position_inverted_index(
        entailments,
        "sentence_1",
        "sentence_1_paragraph",
        "sentence_1_position"
    )
    second_sentence_index = make_sentence_position_inverted_index(
        entailments,
        "sentence_2",
        "sentence_2_paragraph",
        "sentence_2_position"
    )
    unused_sentence_index = make_sentence_position_inverted_index(
        unused_sentences,
        "unused_sentence",
        "unused_sentence_paragraph",
        "unused_sentence_position"
    )
    neutral_entailments = []
    max_both_random = -1
    for strategy in strategies:
        if strategy == "second_rand":
            current_neutral_entailments = pair_neutral_sentences(
                first_sentence_index,
                unused_sentence_index,
                strategy,
                False
            )
            second_rand_count = len(current_neutral_entailments)
            if  second_rand_count > max_both_random:
                max_both_random = second_rand_count
        elif strategy == "first_rand":
            current_neutral_entailments = pair_neutral_sentences(
                second_sentence_index,
                unused_sentence_index,
                strategy,
                True
            )
            first_rand_count = len(current_neutral_entailments)
            if  first_rand_count > max_both_random:
                max_both_random = first_rand_count
        elif strategy == "both_entailed":
            current_neutral_entailments = pair_neutral_sentences(
                first_sentence_index,
                second_sentence_index,
                strategy,
                False
            )
        elif strategy == "both_random":
            current_neutral_entailments = pair_neutral_sentences(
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

    neutral_entailments = deduplicate_neutral_entailments(
        neutral_entailments
    )
    n_non_neutral = len(entailments)
    n_neutral = int(n_non_neutral * ratio_neutral)
    n_neutral = min(len(neutral_entailments), n_neutral)

    if n_neutral == 0:
        return []
    elif n_neutral == len(neutral_entailments):
        return neutral_entailments
    else:
        strategy_classes = [
            ent["connector_type"] for ent in neutral_entailments
        ]
        try:  # FIXME bad code flow control
            neutral_entailments, _ = train_test_split(
                neutral_entailments,
                train_size=n_neutral / len(neutral_entailments),
                random_state=RANDOM_SEED,
                stratify=strategy_classes
            )
        except:
            neutral_entailments = random.sample(
                neutral_entailments,
                n_neutral
            )
    return neutral_entailments

def clean_sentence(sentence):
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

def normalize_sentence(text):
    text = text.strip()
    if text[0] == ",":
        text = text[1:]
        text = text.strip()
    text = text[0].lower() + text[1:]
    return text

def find_entailments(
    paragraphs: List,
    connectors: dict,
    n_neighbors: int,
    strategies: List[str],
    ratio_neutral: float
):
    entailments = []
    for paragraph_index, paragraph in enumerate(paragraphs):
        normalized_paragraph = [
            clean_sentence(
                unidecode(sentence).lower().strip()
            )
            for sentence in paragraph
        ]
        for sentence_pos, sentence in enumerate(normalized_paragraph):
            for connector_type, connector_texts in connectors.items():
                for connector_text in connector_texts:
                    if sentence.startswith(connector_text):
                        min_neighbor_index = max(
                            sentence_pos - n_neighbors - 1,
                            0
                        )
                        clean_sentence_2 = clean_sentence(
                            paragraph[sentence_pos][len(connector_text):].strip()
                        )
                        if len(clean_sentence_2) == 0:
                            continue
                        for neighbor_index in range(sentence_pos - 1, min_neighbor_index, -1):
                            clean_sentence_1 = clean_sentence(paragraph[neighbor_index])
                            if len(clean_sentence_1) == 0:
                                continue
                            entailments.append({
                                "sentence_1": clean_sentence_1,
                                "sentence_2": clean_sentence_2,
                                "connector": connector_text,
                                "connector_type": connector_type,
                                "distance": sentence_pos - neighbor_index,
                                "sentence_1_paragraph": paragraph_index,
                                "sentence_1_position": neighbor_index,
                                "sentence_2_paragraph": paragraph_index,
                                "sentence_2_position": sentence_pos
                            })

    unused_sentences = find_unused_sentences(
        paragraphs,
        entailments
    )

    # Downsample unused sentences to avoid memory leak
    # Up to 10 times the number of entailed sentences
    unused_sentences = random.sample(
        unused_sentences,
        k=min(10*len(entailments), len(unused_sentences))
    )

    neutral_entailments = make_neutral_entailments(
        entailments,
        unused_sentences,
        strategies,
        ratio_neutral
    )

    entailments.extend(neutral_entailments)
    
    for entailment in entailments:
        entailment["sentence_1"] = normalize_sentence(entailment["sentence_1"])
        entailment["sentence_2"] = normalize_sentence(entailment["sentence_2"])

    return entailments


def entailments_to_disk(text: dict, connectors: dict, folder: str, n_neighbors: int, strategies: List[str], ratio_neutral: int):
    paragraphs = text.pop("text")
    entailments = find_entailments(paragraphs, connectors, n_neighbors, strategies, ratio_neutral)
    gc.collect()
    if len(entailments) == 0:
        return
    text_id = text.get("id")
    saving_file = f"{folder}/{text_id}.jsonl"
    writting_mode = "w" if not os.path.exists(saving_file) else "a"
    with open(saving_file, writting_mode,  encoding="utf-8") as f:
        entailment_texts = []
        for entailment in entailments:
            entailment.update(text)
            entailment_text = json.dumps(entailment, ensure_ascii=False)
            entailment_texts.append(entailment_text)
        text = "\n".join(entailment_texts)
        if len("text") == 0:
            return
        f.write(text)
    gc.collect()


class PairFormattor:
    def __init__(self, connectors, texts, folder, n_neighbors, strategies, ratio_neutral):
        self.connectors = connectors
        self.texts = texts
        self.folder = folder
        self.n_neighbors = n_neighbors
        self.strategies = strategies
        self.ratio_neutral = ratio_neutral
    
    def write_pairs(self):
        
        _ = Parallel(n_jobs=-1, verbose=10, backend="multiprocessing")(delayed(entailments_to_disk)(
                text,
                self.connectors,
                self.folder,
                self.n_neighbors,
                self.strategies,
                self.ratio_neutral
            )
            for text in self.texts
        )

