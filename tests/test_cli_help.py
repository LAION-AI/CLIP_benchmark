"""Check eval help groups and parsing behavior."""
import re
import sys

import pytest

from clip_benchmark.cli import get_parser_args


def parse_eval(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["clip_benchmark", "eval", *args])
    return get_parser_args()[1]


def test_eval_help_groups(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        parse_eval(monkeypatch, "--help")
    assert exc.value.code == 0
    # argparse can color both the headings and the options (Python 3.14+).
    help_text = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
    # Read definitions, not mentions of flags in usage or descriptions.
    sections = {}
    for block in help_text.split("\n\n"):
        heading, _, body = block.partition("\n")
        sections[heading] = {
            line.split()[0] for line in body.splitlines()
            if line.startswith("  --")
        }
    for heading, flags in {
        "Dataset and splits:": {
            "--dataset", "--dataset_root", "--split", "--test_split",
            "--train_split", "--val_split", "--val_proportion",
            "--annotation_file", "--wds_cache_dir",
        },
        "Model and weights:": {
            "--model", "--pretrained", "--pretrained_model",
            "--model_cache_dir", "--model_type",
        },
        "Evaluation tasks:": {
            "--task", "--recall_k", "--fewshot_k", "--fewshot_epochs",
            "--fewshot_lr", "--skip_load", "--normalize", "--feature_root",
            "--custom_classname_file", "--custom_template_file", "--language",
            "--load_clfs",
        },
        "Runtime:": {
            "--no_amp", "--num_workers", "--distributed", "--seed",
            "--batch_size",
        },
        "Output:": {
            "--dump_classnames", "--dump_templates", "--output", "--quiet",
            "--save_clf", "--skip_existing",
        },
    }.items():
        assert flags <= sections.get(heading, set()), heading


@pytest.mark.parametrize("flag,value,expected", [
    ("--val_split", "validation", ["validation"]),
    ("--val_proportion", "0.25", [0.25]),
])
def test_eval_validation_split_options(monkeypatch, flag, value, expected):
    args = parse_eval(
        monkeypatch, "--dataset", "dummy", "--pretrained_model", "m,p",
        "--test_split", "dev", "--no_amp", flag, value,
    )
    assert (args.split, args.amp, args.batch_size) == ("dev", False, 64)
    assert getattr(args, flag[2:]) == expected


def test_eval_validation_splits_remain_exclusive(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        parse_eval(
            monkeypatch, "--dataset", "dummy", "--pretrained_model", "m,p",
            "--val_split", "validation", "--val_proportion", "0.25",
        )
    assert exc.value.code == 2
    error = capsys.readouterr().err.splitlines()[-1]
    assert "--val_split" in error and "--val_proportion" in error
