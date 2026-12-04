"""Tests for `showUtilization` output.

Snapshots use fake output; `real_gpus` tests run the installed nvidia-smi.
"""

import pytest
from helpers import SetSmiOutput, smi_output, smi_row

import gputil

ROWS = (
    smi_row(0, util="25", mem_used="250", mem_free="750"),
    smi_row(
        1, util="100", mem_total="24564", mem_used="24564", mem_free="0", temp="83"
    ),
)


@pytest.fixture
def two_gpus(fake_smi: SetSmiOutput) -> None:
    """Report one partly used GPU and one fully used GPU."""
    fake_smi(smi_output(*ROWS))


def printed_lines(capsys: pytest.CaptureFixture[str]) -> list[str]:
    """Return captured stdout split into lines."""
    return capsys.readouterr().out.splitlines()


@pytest.mark.usefixtures("two_gpus")
def test_default_table(capsys: pytest.CaptureFixture[str]) -> None:
    gputil.showUtilization()

    assert printed_lines(capsys) == [
        "| ID | GPU  | MEM  |",
        "--------------------",
        "|  0 |  25% |  25% |",
        "|  1 | 100% | 100% |",
    ]


def test_all_attributes_table_has_a_row_per_gpu(
    real_gpus: list[gputil.GPU], capsys: pytest.CaptureFixture[str]
) -> None:
    gputil.showUtilization(all=True)

    header, separator, *rows = printed_lines(capsys)
    assert header.startswith("| ID | Name ")
    assert separator == "-" * len(header)
    assert len(rows) == len(real_gpus)
    for row, gpu in zip(rows, real_gpus, strict=True):
        assert len(row) == len(header)
        assert gpu.uuid in row
        assert gpu.name in row


@pytest.mark.usefixtures("two_gpus")
def test_custom_attr_list(capsys: pytest.CaptureFixture[str]) -> None:
    attr_list: list[list[gputil.AttrSpec]] = [
        [
            {"attr": "name", "name": "Name"},
            {"attr": "memoryFree", "name": "Free", "suffix": "MB", "precision": 0},
        ]
    ]

    gputil.showUtilization(attrList=attr_list)

    assert printed_lines(capsys) == [
        "| Name                    | Free  |",
        "-----------------------------------",
        "| NVIDIA GeForce RTX 4090 | 750MB |",
        "| NVIDIA GeForce RTX 4090 |   0MB |",
    ]


@pytest.mark.usefixtures("no_nvidia_smi")
def test_no_gpus_prints_header_only(capsys: pytest.CaptureFixture[str]) -> None:
    gputil.showUtilization()

    header = "| ID | GPU | MEM |"
    assert printed_lines(capsys) == [header, "-" * len(header)]


@pytest.mark.usefixtures("two_gpus")
def test_unformattable_value_raises_type_error() -> None:
    attr_list: list[list[gputil.AttrSpec]] = [
        [{"attr": "id", "name": "ID", "transform": lambda value: [value]}]
    ]

    with pytest.raises(TypeError, match="attribute 'ID'"):
        gputil.showUtilization(attrList=attr_list)
