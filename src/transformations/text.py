"""Stubs for text normalization and linguistic preprocessing."""

from functools import cache
from collections.abc import Mapping
from typing import Any

import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer


@cache
def get_stopwords(language: str = "english") -> frozenset[str]:
    return frozenset(stopwords.words(language))


def text_lowercase(
    train_df: pd.DataFrame, test_df: pd.DataFrame, operation: Mapping[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lowercase text in ``column``; ``output_columns`` names the result."""
    column = operation["column"]

    train_df[column] = train_df[column].str.lower()
    test_df[column] = test_df[column].str.lower()

    return (
        train_df,
        test_df,
    )


def text_tokenization(text: str) -> list[str]:
    """Tokenize text in ``column``; ``output_columns`` names the result."""

    return TreebankWordTokenizer().tokenize(text)


def stopword_removal(
    train_df: pd.DataFrame, test_df: pd.DataFrame, operation: Mapping[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove stop words from ``column``; ``output_columns`` names the result.

    The agent specifies no required ``parameters``; language or stop-word
    settings may be supplied when an implementation defines them.
    """

    column = operation["column"]
    stop_words = get_stopwords("english")

    def remove_stopwords(text):
        if isinstance(text, str):
            tokens = text_tokenization(text.lower())
        if isinstance(text, list) and all(isinstance(item, str) for item in text):
            tokens = text
        else:
            raise ("text is not of type s`tr or of list of strings")

        filtered_tokens = [token for token in tokens if token not in stop_words]
        return filtered_tokens

    for df in (train_df, test_df):
        df[column] = df[column].map(remove_stopwords, na_action="ignore")

    return train_df, test_df


def stemming(
    train_df: pd.DataFrame, test_df: pd.DataFrame, operation: Mapping[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stem text in ``column``; ``output_columns`` names the result."""
    column = operation["column"]
    stemmer = SnowballStemmer("english")

    def stem_text(text):
        if not isinstance(text, str):
            return ""

        tokens = text_tokenization(text.lower())
        stems = [stemmer.stem(token) for token in tokens]
        return " ".join(stems)

    for df in (train_df, test_df):
        df[column] = df[column].map(stem_text, na_action="ignore")

    return train_df, test_df


def lemmatization(
    train_df: pd.DataFrame, test_df: pd.DataFrame, operation: Mapping[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lemmatize text in ``column``; ``output_columns`` names the result."""

    column = operation["column"]

    lemmatizer = WordNetLemmatizer()

    def lemmatize_text(text):
        if not isinstance(text, str):
            return ""

        tokens = text_tokenization(text.lower())
        lemmas = [lemmatizer.lemmatize(token) for token in tokens]
        return " ".join(lemmas)

    for df in (train_df, test_df):
        df[column] = df[column].map(lemmatize_text, na_action="ignore")

    return train_df, test_df
