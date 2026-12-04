"""Tests for `cudaVisible`: CUDA_VISIBLE_DEVICES filtering and renumbering."""

import warnings

import pytest
from helpers import SetSmiOutput, smi_output, smi_row

import gputil

UUIDS = [f"GPU-{index:08d}-0000-0000-0000-000000000000" for index in range(3)]


@pytest.fixture(autouse=True)
def clean_cuda_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with the CUDA variables unset."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)


@pytest.fixture
def three_gpus(fake_smi: SetSmiOutput) -> None:
    """Report three identical, idle GPUs (indices 0-2)."""
    fake_smi(smi_output(smi_row(0), smi_row(1), smi_row(2)))


def visible_gpus() -> list[tuple[int, str]]:
    """Return (id, uuid) of the GPUs seen with `cudaVisible=True`."""
    return [(gpu.id, gpu.uuid) for gpu in gputil.getGPUs(cudaVisible=True)]


@pytest.mark.usefixtures("three_gpus")
class TestVisibleDevices:
    def test_unset_shows_every_gpu_unchanged(self) -> None:
        assert visible_gpus() == [(0, UUIDS[0]), (1, UUIDS[1]), (2, UUIDS[2])]

    def test_indices_select_and_renumber_in_list_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")

        assert visible_gpus() == [(0, UUIDS[2]), (1, UUIDS[0])]

    def test_full_and_prefix_uuids(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{UUIDS[1]},GPU-00000002")

        assert visible_gpus() == [(0, UUIDS[1]), (1, UUIDS[2])]

    def test_whitespace_around_entries_is_ignored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", " 1 , 2 ")

        assert visible_gpus() == [(0, UUIDS[1]), (1, UUIDS[2])]

    @pytest.mark.parametrize(
        ("value", "expected_uuids"),
        [
            ("", []),
            ("-1", []),
            ("0,7,1", [UUIDS[0]]),
            ("0,,1", [UUIDS[0]]),
            ("1,1,2", [UUIDS[1]]),
            ("GPU-0000000,1", []),
            ("MIG-a1b2c3d4-0000-0000-0000-000000000000,0", []),
        ],
        ids=[
            "empty",
            "minus-one",
            "unknown-index",
            "empty-entry",
            "duplicate",
            "ambiguous-uuid",
            "mig",
        ],
    )
    def test_first_invalid_entry_hides_the_rest(
        self,
        monkeypatch: pytest.MonkeyPatch,
        value: str,
        expected_uuids: list[str],
    ) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)

        assert [uuid for _, uuid in visible_gpus()] == expected_uuids

    def test_ignored_unless_requested(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

        assert [gpu.id for gpu in gputil.getGPUs()] == [0, 1, 2]


class TestSelectionUsesCudaOrdinals:
    def test_get_available_returns_ordinals(
        self, fake_smi: SetSmiOutput, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_smi(smi_output(smi_row(0), smi_row(1), smi_row(2, util="90")))
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,1")

        assert gputil.getAvailable(limit=2, cudaVisible=True) == [1]

    @pytest.mark.usefixtures("three_gpus")
    def test_exclude_id_refers_to_ordinals(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,1")

        assert gputil.getAvailable(excludeID=[0], cudaVisible=True) == [1]

    @pytest.mark.usefixtures("three_gpus")
    def test_get_first_available_passes_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")

        assert gputil.getFirstAvailable(order="last", cudaVisible=True) == [0]

    @pytest.mark.usefixtures("three_gpus")
    def test_show_utilization_lists_visible_gpus(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")

        gputil.showUtilization(
            attrList=[[{"attr": "id", "name": "ID"}]], cudaVisible=True
        )

        assert capsys.readouterr().out.splitlines() == ["| ID |", "------", "|  0 |"]


class TestDeviceOrderWarning:
    @pytest.fixture
    def mixed_gpus(self, fake_smi: SetSmiOutput) -> None:
        """Report two different GPU models."""
        fake_smi(smi_output(smi_row(0, name="NVIDIA T400"), smi_row(1)))

    @pytest.mark.usefixtures("mixed_gpus")
    @pytest.mark.parametrize("visible", [None, "1,0", f"{UUIDS[1]},0"])
    def test_warns_for_mixed_gpus_referenced_by_index(
        self, monkeypatch: pytest.MonkeyPatch, visible: str | None
    ) -> None:
        if visible is not None:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)

        with pytest.warns(UserWarning, match="CUDA_DEVICE_ORDER=PCI_BUS_ID"):
            gputil.getGPUs(cudaVisible=True)

    @pytest.mark.usefixtures("mixed_gpus")
    def test_silent_with_pci_bus_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gputil.getGPUs(cudaVisible=True)

    @pytest.mark.usefixtures("mixed_gpus")
    def test_silent_for_uuid_only_list(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{UUIDS[1]},{UUIDS[0]}")

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gputil.getGPUs(cudaVisible=True)

    @pytest.mark.usefixtures("three_gpus")
    def test_silent_for_identical_gpus(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gputil.getGPUs(cudaVisible=True)
