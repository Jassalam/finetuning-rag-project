"""Shared fixtures. Tests use labeled deterministic substitutes, never downloads."""

from __future__ import annotations

import pytest

from src.config import Settings
from src.data import load_evaluation, load_policies, load_training_files
from src.retrieval import HashEmbedder, PolicyIndex, chunk_documents


class FakeGenerator:
    """Returns canned replies and records every prompt it was given (test only)."""

    name = "fake-generator (test only)"

    def __init__(self, reply: str = "Standard shipping usually takes three to five business days. [shipping]"):
        self.reply = reply
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, messages):
        self.calls.append(messages)
        return self.reply


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings.from_env()


@pytest.fixture(scope="session")
def policies(settings):
    return load_policies(settings.knowledge_base_dir)


@pytest.fixture(scope="session")
def training(settings):
    return load_training_files(settings.training_files)


@pytest.fixture(scope="session")
def evaluation(settings):
    return load_evaluation(settings.evaluation_file)


@pytest.fixture()
def hash_index(policies) -> PolicyIndex:
    index = PolicyIndex(HashEmbedder())
    index.build(chunk_documents(policies))
    return index


@pytest.fixture()
def fake_generator():
    return FakeGenerator
