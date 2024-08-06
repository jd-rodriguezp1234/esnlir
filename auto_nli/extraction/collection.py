"""Page text extraction"""
import os
import gc
import re
import json
from typing import Any, List

from joblib import Parallel, delayed
from tqdm import tqdm

import numpy as np

from auto_nli.extraction.config import acceptedNamespaces, tagRE, CPU_COUNT
from auto_nli.extraction.parsing import Extractor
from auto_nli.extraction.utils import make_folder

class WikipediaCollector:
    """Main class for collection"""
    def __init__(self, text: Any, min_sentence_length: int, collection_folder: str):
        self.text = text
        self.min_sentence_length = min_sentence_length
        (self.urlbase,
        self.templateNamespace,
        self.knownNamespaces,
        self.templatePrefix,
        self.modulePrefix) = self.__extract_template_namespaces(text)
        self.collection_folder = collection_folder
        self.file_paths = []
        make_folder(self.collection_folder)

    @staticmethod
    def __extract_template_namespaces(text: Any):
        """Extracts template and module info from dump
        :param text: the text of a wikipedia file dump.
        """
        urlbase = ''
        templateNamespace = ''
        templatePrefix = ''
        modulePrefix = ''
        knownNamespaces = set(['Template'])
        for line in text:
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
        for line in self.text:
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
                    file_path = os.path.join(self.collection_folder, f"{id}.json")
                    self.file_paths.append(file_path)
                    with open(file_path, "w") as f:
                        json.dump(
                            {
                                "id": id,
                                "revid": revid,
                                "title": title,
                                "page": page
                            },
                            f
                        )
                    last_id = id
                id = ''
                revid = ''
                page = []
                inText = False
                redirect = False

    def extract_page_text(self, file_path: str):
        """Extracts text from single page"""
        with open(file_path, "r") as f:
            file_data = json.load(f)
            id = file_data["id"]
            revid = file_data["revid"]
            urlbase = self.urlbase
            title = file_data["title"]
            page = file_data["page"]        
        extractor = Extractor(id, revid, urlbase, title, page, self.min_sentence_length)
        gc.collect()
        with open(file_path, "w") as f:
            json.dump(
                {
                "id": id,
                "revid": revid,
                "urlbase": urlbase,
                "title": title,
                "text": extractor.extract()
            },
            f
        )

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