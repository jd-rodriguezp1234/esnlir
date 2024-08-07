"""Page text extraction"""
import os
import gc
import re
import json

from joblib import Parallel, delayed

import spacy
import numpy as np
from tqdm import tqdm

from auto_nli.extraction.config import acceptedNamespaces, tagRE, CPU_COUNT
from auto_nli.extraction.parsing import Extractor
from auto_nli.extraction.utils import make_folder
from auto_nli.extraction.pair_formation import PairExtactor
from auto_nli.extraction.utils import load_dump


class Collector:
    """Main class for collection"""
    def __init__(
        self,
        dump_path: str,
        min_sentence_length: int,
        collection_folder: str,
        connectors: dict,
        n_neighbors: int,
        strategies: list[str],
        max_articles: int,
        ratio_neutral: float,
        sentence_parser: str,
        subject_tags: list[str],
        predicate_tags: list[str]
    ):
        self.dump = dump_path
        self.min_sentence_length = min_sentence_length
        (self.urlbase,
        self.templateNamespace,
        self.knownNamespaces,
        self.templatePrefix,
        self.modulePrefix) = self.__extract_template_namespaces()
        self.collection_folder = collection_folder
        self.file_paths = []
        make_folder(self.collection_folder)

        self.connectors = connectors
        self.n_neighbors = n_neighbors
        self.strategies = strategies
        self.ratio_neutral = ratio_neutral
        self.max_articles = max_articles

        self.output_file = os.path.join(
            self.collection_folder,
            self.dump.split("/")[-1].split(".")[0] + ".jsonl"
        )

        self.sentence_parser = sentence_parser
        self.subject_tags = subject_tags
        self.predicate_tags = predicate_tags

    def __extract_template_namespaces(self):
        """Extracts template and module info from dump
        :param text: the text of a wikipedia file dump.
        """
        urlbase = ''
        templateNamespace = ''
        templatePrefix = ''
        modulePrefix = ''
        knownNamespaces = set(['Template'])
        for line in load_dump(self.dump):
            line = line #.decode('utf-8')
            m = tagRE.search(line)
            if not m:
                continue
            tag = m.group(2)
            if tag == 'base':
                # discover urlbase from auto_nli.extraction
                base = m.group(3)
                urlbase = base[:base.rfind("/")]
            elif tag == 'namespace':
                knownNamespaces.add(m.group(3))
                if re.search('key="10"', line):
                    templateNamespace = m.group(3)
                    templatePrefix = templateNamespace + ':'
                elif re.search('key="828"', line):
                    moduleNamespace = m.group(3)
                    modulePrefix = moduleNamespace + ':'
            elif tag == '/siteinfo':
                break
        return urlbase, templateNamespace, knownNamespaces, templatePrefix, modulePrefix 
    
    def collect_pages(self):
        """
        :param text: the text of a wikipedia file dump.
        """
        # we collect individual lines, since str.join() is significantly faster
        # than concatenation
        page = []
        id = ''
        revid = ''
        last_id = ''
        inText = False
        redirect = False
        article_count = 0
        for line in load_dump(self.dump):
            if '<' not in line:     # faster than doing re.search()
                if inText:
                    page.append(line)
                continue
            m = tagRE.search(line)
            if not m:
                continue
            tag = m.group(2)
            if tag == 'page':
                page = []
                redirect = False
            elif tag == 'id' and not id:
                id = m.group(3)
            elif tag == 'id' and id: # <revision> <id></id> </revision>
                revid = m.group(3)
            elif tag == 'title':
                title = m.group(3)
            elif tag == 'redirect':
                redirect = True
            elif tag == 'text':
                inText = True
                line = line[m.start(3):m.end(3)]
                page.append(line)
                if m.lastindex == 4:  # open-close
                    inText = False
            elif tag == '/text':
                if m.group(1):
                    page.append(m.group(1))
                inText = False
            elif inText:
                page.append(line)
            elif tag == '/page':
                colon = title.find(':')
                if (colon < 0 or (title[:colon] in acceptedNamespaces) and id != last_id and
                        not redirect and not title.startswith(self.templateNamespace)):
                    file_path = os.path.join(self.collection_folder, f"{id}.npy")
                    self.file_paths.append(file_path)
                    np.save(
                        file_path,
                        {
                            "id": id,
                            "revid": revid,
                            "title": title,
                            "page": page
                        }
                    )
                    last_id = id
                    article_count += 1
                    if (self.max_articles > 0) and article_count == self.max_articles:
                        break
                id = ''
                revid = ''
                page = []
                inText = False
                redirect = False

    def extract_page_text(self, file_path: str):
        """Extracts text from single page"""
        file_data = np.load(file_path, allow_pickle=True).tolist()
        id = file_data["id"]
        revid = file_data["revid"]
        urlbase = self.urlbase
        title = file_data["title"]
        page = file_data["page"]        
        extractor = Extractor(id, revid, urlbase, title, page, self.min_sentence_length)
        page_data = {
            "id": id,
            "revid": revid,
            "urlbase": urlbase,
            "title": title,
            "text": extractor.extract()
        }
        PairExtactor(
            self.connectors,
            file_path,
            page_data,
            self.n_neighbors,
            self.strategies,
            self.ratio_neutral
        ).extract_entailments()
        gc.collect()


    def extract_chunk_article_texts(self, chunk: list[str]):
        for file_path in chunk:
            self.extract_page_text(
                file_path
            )

    def extract_article_texts(self):
        article_chunks = np.array_split(np.array(self.file_paths), CPU_COUNT)
        Parallel(n_jobs=CPU_COUNT, verbose=10)(
            delayed(self.extract_chunk_article_texts)(
                chunk
            )
            for chunk in article_chunks
        )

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
    
    def extract_complete_pairs(self, file_path):
        page_pairs = np.load(file_path, allow_pickle=True).tolist()
        if self.sentence_parser is None:
            return page_pairs
        page_pairs = [
            pair for pair in page_pairs
            if self.check_pair_completeness(pair)
        ]

        if len(page_pairs) == 0:
            return []
        return page_pairs
    
    def select_complete_sentences(self):
        try:
            self.sentence_parser = spacy.load(
                self.sentence_parser,
                disable=["tok2vec", "parser", "senter", "attribute_ruler", "lemmatizer", "ner"]
            )
        except:
            try:
                os.system(f"python -m spacy download {self.sentence_parser}")
                self.sentence_parser = spacy.load(
                    self.sentence_parser,
                    disable=["tok2vec", "parser", "senter", "attribute_ruler", "lemmatizer", "ner"]
                )
            except:
                print("Invalid sentence parser, search for the correct language models in spacy")
                self.sentence_parser = None

        with open(self.output_file, "w") as f:
            for file_path in tqdm(self.file_paths):
                complete_pairs = self.extract_complete_pairs(file_path)
                for complete_pair in complete_pairs:
                    f.write(json.dumps(complete_pair))
                    f.write("\n")
                os.remove(file_path)

    def update_file_paths(self):
        self.file_paths = sorted([
            os.path.join(self.collection_folder, file_path)
            for file_path in os.listdir(self.collection_folder)
            if "npy" in file_path
        ])

    def run(self):
        print("Separating pages into multiple files for parallelization")
        self.collect_pages()
        print("Extracting premise-hypothesis pairs from each file")
        self.extract_article_texts()
        self.update_file_paths()
        print("Extracting pairs with complete sentences")
        self.select_complete_sentences()
        print(f"FINISHED EXTRACTING EXAMPLES TO: {self.output_file}")
