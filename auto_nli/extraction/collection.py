"""Page text extraction"""
import os
import gc
import re
import json
from typing import Any, List

from joblib import Parallel, delayed
from tqdm import tqdm

import spacy
import numpy as np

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
        ratio_neutral: float,
        sentence_parser: str,
        subject_tags: list[str],
        predicate_tags: list[str]
    ):
        self.dump = load_dump(dump_path)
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

        try:
            self.sentence_parser = spacy.load(sentence_parser)
        except:
            os.system(f"python -m spacy download {sentence_parser}")
            self.sentence_parser = spacy.load(sentence_parser)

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
        for line in self.dump:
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
        for line in self.dump:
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
            self.ratio_neutral,
            self.sentence_parser,
            self.subject_tags,
            self.predicate_tags
        ).extract_entailments()

    def extract_chunk_article_texts(self, chunk: list[str]):
        for file_path in chunk:
            self.extract_page_text(
                file_path
            )

    def extract_article_texts(self):
        article_chunks = np.array_split(np.array(self.file_paths), CPU_COUNT)
        Parallel(n_jobs=CPU_COUNT, verbose=10, backend="threading")(
            delayed(self.extract_chunk_article_texts)(
                chunk
            )
            for chunk in article_chunks
        )