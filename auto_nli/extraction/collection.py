"""Page text extraction"""
import os
import gc
import re
import json
import itertools
import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')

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
        ratio_neutral: float
    ):
        self.dump = dump_path
        self.min_sentence_length = min_sentence_length
        (self.urlbase,
        self.templateNamespace,
        self.knownNamespaces,
        self.templatePrefix,
        self.modulePrefix) = self.__extract_template_namespaces()
        self.collection_folder = collection_folder
        make_folder(self.collection_folder)

        self.connectors = connectors
        self.n_neighbors = n_neighbors
        self.strategies = strategies
        self.ratio_neutral = ratio_neutral
        self.max_articles = max_articles

        self.file_paths = []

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
                    yield (id, revid, title, page)
                    last_id = id
                    article_count += 1
                    if (self.max_articles > 0) and article_count == self.max_articles:
                        break
                id = ''
                revid = ''
                page = []
                inText = False
                redirect = False

    @staticmethod
    def extract_page_text(
        id,
        revid,
        title,
        page,
        urlbase,
        min_sentence_length,
        connectors,
        n_neighbors,
        strategies,
        ratio_neutral,
        save_folder
    ):
        """Extracts text from single page"""
        gc.collect()
        extractor = Extractor(id, revid, urlbase, title, page, min_sentence_length)
        page_data = {
            "id": id,
            "revid": revid,
            "urlbase": urlbase,
            "title": title,
            "text": extractor.extract()
        }
        return PairExtactor(
            connectors,
            page_data,
            n_neighbors,
            strategies,
            ratio_neutral,
            save_folder
        ).extract_entailments()

    def extract_article_texts(self):
        Parallel(n_jobs=-1, verbose=10)(
            delayed(self.extract_page_text)(
                id,
                revid,
                title,
                page,
                self.urlbase,
                self.min_sentence_length,
                self.connectors,
                self.n_neighbors,
                self.strategies,
                self.ratio_neutral,
                self.collection_folder
            )
            for id, revid, title, page  in self.collect_pages()
        )

    def update_file_paths(self):
        self.file_paths = sorted([
            os.path.join(self.collection_folder, file_path)
            for file_path in os.listdir(self.collection_folder)
            if "npy" in file_path
        ])

    def run(self):
        print("Extracting premise-hypothesis pairs from each file")
        self.extract_article_texts()
        self.update_file_paths()
        return self.file_paths
