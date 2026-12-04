from pathlib import Path

import pytest

from training.prepare_dataset import main, scan, split


def test_split_keeps_same_crab_in_one_partition(tmp_path):
    for label in ("lot", "binh_thuong"):
        for index in range(6):
            image = tmp_path / f"{label}_20261204-1212{index:02d}-000_abcd_crab-{index}.jpg"
            image.touch()

    items, skipped = scan(tmp_path)
    train, validation, _ = split(items, val_ratio=0.25, seed=7)

    assert skipped == 0
    train_groups = {item["group"] for item in train}
    validation_groups = {item["group"] for item in validation}
    assert train_groups.isdisjoint(validation_groups)
    assert {item["label"] for item in items} == {"molt", "normal"}


def test_dataset_preparation_refuses_existing_output_directory(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "dataset"
    source.mkdir()
    output.mkdir()

    with pytest.raises(SystemExit):
        main(["--src", str(source), "--out", str(output)])

    assert output.is_dir()
