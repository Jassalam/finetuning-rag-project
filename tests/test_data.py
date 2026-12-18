from dataclasses import replace

from src.data import EvaluationCase, validate_data


def test_supplied_data_passes_contracts(policies, training, evaluation):
    report = validate_data(policies, training, evaluation)
    assert report.ok, report.errors


def test_every_training_example_has_required_fields(training):
    for ex in training:
        assert ex.id and ex.context and ex.question and ex.answer and ex.reference_ids


def test_known_overlap_is_reported_as_warning(policies, training, evaluation):
    report = validate_data(policies, training, evaluation)
    assert any("eval-annual-refund" in w and "train-subscription-02" in w for w in report.warnings)


def test_unknown_training_source_is_an_error(policies, training, evaluation):
    bad = [replace(training[0], reference_ids=["warranty"])] + training[1:]
    report = validate_data(policies, bad, evaluation)
    assert any("warranty" in e for e in report.errors)


def test_answer_citing_outside_reference_ids_is_an_error(policies, training, evaluation):
    bad = [replace(training[0], answer="Refund it. [shipping]")] + training[1:]
    assert not validate_data(policies, bad, evaluation).ok


def test_duplicate_evaluation_ids_are_an_error(policies, training, evaluation):
    report = validate_data(policies, training, evaluation + [evaluation[0]])
    assert any("duplicate evaluation id" in e for e in report.errors)


def test_evaluation_copied_into_training_is_an_error(policies, training, evaluation):
    leaked = EvaluationCase(
        id="eval-leak",
        question=training[0].question,
        expected_sources=["refunds"],
        required_terms=[],
        forbidden_terms=[],
        should_abstain=False,
    )
    report = validate_data(policies, training, evaluation + [leaked])
    assert any("exact copy" in e for e in report.errors)


def test_policy_ids_are_filename_stems(policies):
    assert {p.doc_id for p in policies} == {
        "account-security",
        "incidents",
        "refunds",
        "response-style",
        "shipping",
        "subscriptions",
    }


def test_experiment_examples_are_valid_and_separate_from_evaluation(settings, policies, training, evaluation):
    from src.data import load_training

    extra = load_training(settings.knowledge_base_dir.parent / "experiments" / "abstention_examples.jsonl")
    report = validate_data(policies, training + extra, evaluation)
    assert report.ok, report.errors
    assert not any("train-abstain" in w for w in report.warnings)


def test_holdout_v2_is_valid_and_unseen(settings, policies, training, evaluation):
    from src.data import load_evaluation, load_training

    holdout = load_evaluation(settings.holdout_file)
    experiments = load_training(settings.knowledge_base_dir.parent / "experiments" / "abstention_examples.jsonl")
    report = validate_data(policies, training + experiments, evaluation + holdout)
    assert report.ok, report.errors
    # Deliberate minimal pairs: same wording as a supported question, but the
    # policy does not answer them, so the correct behavior is the opposite.
    intended = ("v2-uns-incomplete-duplicate overlaps training example train-refund-03",
                "v2-uns-address-fee overlaps evaluation case eval-packed-address")
    unexpected = [w for w in report.warnings if w.startswith("v2-") and not w.startswith(intended)]
    assert not unexpected, unexpected
    assert sum(not c.should_abstain for c in holdout) >= 8
    assert sum(c.should_abstain for c in holdout) >= 10


def test_holdout_v3_is_balanced_and_unseen(settings, policies, training, evaluation):
    from src.data import load_evaluation, load_training

    evaluation_dir = settings.evaluation_file.parent
    v2 = load_evaluation(evaluation_dir / "holdout_v2.json")
    v3 = load_evaluation(evaluation_dir / "holdout_v3.json")
    experiments = load_training(settings.knowledge_base_dir.parent / "experiments" / "abstention_examples.jsonl")
    report = validate_data(policies, training + experiments, evaluation + v2 + v3)
    assert report.ok, report.errors
    assert not [w for w in report.warnings if w.startswith("v3-") or "evaluation case v3-" in w], report.warnings
    assert sum(not c.should_abstain for c in v3) == sum(c.should_abstain for c in v3) == 15


def test_holdout_v4_is_balanced_and_unseen(settings, policies, training, evaluation):
    from src.data import load_evaluation, load_training

    evaluation_dir = settings.evaluation_file.parent
    earlier = [c for v in ("v2", "v3") for c in load_evaluation(evaluation_dir / f"holdout_{v}.json")]
    v4 = load_evaluation(evaluation_dir / "holdout_v4.json")
    experiments = load_training(settings.knowledge_base_dir.parent / "experiments" / "abstention_examples.jsonl")
    report = validate_data(policies, training + experiments, evaluation + earlier + v4)
    assert report.ok, report.errors
    assert not [w for w in report.warnings if w.startswith("v4-") or "evaluation case v4-" in w], report.warnings
    assert sum(not c.should_abstain for c in v4) == sum(c.should_abstain for c in v4) == 15


def test_holdout_v5_is_balanced_and_unseen(settings, policies, training, evaluation):
    from src.data import load_evaluation, load_training

    evaluation_dir = settings.evaluation_file.parent
    earlier = [c for v in ("v2", "v3", "v4") for c in load_evaluation(evaluation_dir / f"holdout_{v}.json")]
    v5 = load_evaluation(evaluation_dir / "holdout_v5.json")
    experiments = load_training(settings.knowledge_base_dir.parent / "experiments" / "abstention_examples.jsonl")
    report = validate_data(policies, training + experiments, evaluation + earlier + v5)
    assert report.ok, report.errors
    assert not [w for w in report.warnings if w.startswith("v5-") or "evaluation case v5-" in w], report.warnings
    assert sum(not c.should_abstain for c in v5) == sum(c.should_abstain for c in v5) == 15
