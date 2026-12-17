"""Training-format tests. Use the locally cached tokenizer; skip if it is unavailable."""

import json
from dataclasses import replace

import pytest

from src.training import IGNORE_INDEX, SUMMARY_FILE, SequenceTooLongError, encode_example, load_training_summary


@pytest.fixture(scope="module")
def tokenizer(settings):
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            settings.base_model, revision=settings.base_model_revision, local_files_only=True
        )
    except OSError:
        pytest.skip("base tokenizer not cached locally")


def test_prompt_tokens_are_masked_from_loss(tokenizer, training):
    ex = training[0]
    enc = encode_example(tokenizer, ex.context, ex.question, ex.answer, 256)
    labelled = [t for t, label in zip(enc["input_ids"], enc["labels"]) if label != IGNORE_INDEX]
    assert enc["labels"][0] == IGNORE_INDEX
    decoded = tokenizer.decode(labelled)
    assert decoded.startswith(ex.answer) and ex.question not in decoded


def test_every_training_example_fits(tokenizer, training, settings):
    for ex in training:
        encode_example(tokenizer, ex.context, ex.question, ex.answer, settings.max_sequence_length)


def test_overlength_example_fails_loudly(tokenizer, training):
    ex = training[0]
    with pytest.raises(SequenceTooLongError):
        encode_example(tokenizer, ex.context, ex.question, ex.answer, 20)


def test_stale_adapter_is_refused(tmp_path, settings):
    data = tmp_path / "train.jsonl"
    data.write_text("{}\n")
    s = replace(settings, adapter_path=tmp_path / "adapter", training_files=(data,))
    s.adapter_path.mkdir()
    summary = {"base_model": s.base_model, "base_model_revision": s.base_model_revision, "training_sha256": "0" * 64}
    (s.adapter_path / SUMMARY_FILE).write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="training data changed"):
        load_training_summary(s)
