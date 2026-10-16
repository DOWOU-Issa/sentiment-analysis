"""Nettoyage et normalisation des critiques avant vectorisation."""

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for path, name in (("corpora/stopwords", "stopwords"), ("corpora/wordnet", "wordnet"),
                   ("tokenizers/punkt", "punkt"), ("tokenizers/punkt_tab", "punkt_tab")):
    try:
        nltk.data.find(path)
    except LookupError:
        try:
            nltk.data.find(path + ".zip")
        except LookupError:
            nltk.download(name, quiet=True)


class TextPreprocessor:
    """Minuscules, suppression du HTML, de la ponctuation et des chiffres,
    retrait des stopwords puis lemmatisation."""

    def __init__(self, language="english"):
        self.stop_words = set(stopwords.words(language))
        self.lemmatizer = WordNetLemmatizer()

    @staticmethod
    def clean_text(text):
        text = text.lower()
        text = re.sub(r"<br\s*/?>", " ", text)
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\d+", "", text)
        return " ".join(text.split())

    def preprocess(self, text):
        tokens = nltk.word_tokenize(self.clean_text(text))
        tokens = [t for t in tokens if t not in self.stop_words]
        return " ".join(self.lemmatizer.lemmatize(t) for t in tokens)
