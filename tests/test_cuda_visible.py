"""Tests for `cudaVisible`: CUDA_VISIBLE_DEVICES filtering and renumbering.

Visibility tests run the installed nvidia-smi; the device-order warning tests use
fake output, since they need differing GPU models.
"""

import math
import warnings

import pytest
from helpers import SetSmiOutput, select_all, smi_output, smi_row

import gputil

FAKE_UUIDS = [f"GPU-{index:08d}-0000-0000-0000-000000000000" for index in range(2)]


@pytest.fixture(autouse=True)
def clean_cuda_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with the CUDA variables unset."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)


@pytest.fixture
def pci_bus_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Silence the device-order warning on machines with mixed GPU models."""
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def visible_gpus() -> list[tuple[int, str]]:
    """Return (id, uuid) of the GPUs seen with `cudaVisible=True`."""
    return [(gpu.id, gpu.uuid) for gpu in gputil.getGPUs(cudaVisible=True)]


def numbered(gpus: list[gputil.GPU]) -> list[tuple[int, str]]:
    """Return (CUDA ordinal, uuid) for GPUs CUDA would number in this order."""
    return list(enumerate(gpu.uuid for gpu in gpus))


@pytest.mark.usefixtures("pci_bus_order")
class TestVisibleDevices:
    def test_unset_shows_every_gpu_unchanged(self, real_gpus: list[gputil.GPU]) -> None:
        assert visible_gpus() == [(gpu.id, gpu.uuid) for gpu in real_gpus]

    def test_indices_select_and_renumber_in_list_order(
        self, real_gpus: list[gputil.GPU], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reordered = real_gpus[::-1]
        monkeypatch.setenv(
            "CUDA_VISIBLE_DEVICES", ",".join(str(gpu.id) for gpu in reordered)
        )

        assert visible_gpus() == numbered(reordered)

    def test_uuids_select_and_renumber_in_list_order(
        self, real_gpus: list[gputil.GPU], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reordered = real_gpus[::-1]
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(g.uuid for g in reordered))

        assert visible_gpus() == numbered(reordered)

    def test_unique_uuid_prefix_selects_a_gpu(
        self, real_gpus: list[gputil.GPU], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        gpu = real_gpus[-1]
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu.uuid[:12])

        assert visible_gpus() == [(0, gpu.uuid)]

    @pytest.mark.parametrize(
        ("value", "expected_indices"),
        [
            (" 0 ", [0]),
            ("", []),
            ("-1", []),
            ("0,999,0", [0]),
            ("0,,0", [0]),
            ("0,0", [0]),
            ("GPU-zzzzzzzz,0", []),
            ("MIG-a1b2c3d4-0000-0000-0000-000000000000,0", []),
        ],
        ids=[
            "whitespace",
            "empty",
            "minus-one",
            "unknown-index",
            "empty-entry",
            "duplicate",
            "unknown-uuid",
            "mig",
        ],
    )
    def test_first_invalid_entry_hides_the_rest(
        self,
        real_gpus: list[gputil.GPU],
        monkeypatch: pytest.MonkeyPatch,
        value: str,
        expected_indices: list[int],
    ) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)

        assert visible_gpus() == numbered([real_gpus[i] for i in expected_indices])

    def test_ignored_unless_requested(
        self, real_gpus: list[gputil.GPU], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "999")

        assert [gpu.uuid for gpu in gputil.getGPUs()] == [gpu.uuid for gpu in real_gpus]


@pytest.mark.usefixtures("pci_bus_order")
class TestSelectionUsesCudaOrdinals:
    @pytest.fixture(autouse=True)
    def only_last_gpu_visible(
        self, real_gpus: list[gputil.GPU], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Expose only the last GPU, which CUDA numbers 0."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", str(real_gpus[-1].id))

    def test_get_first_available_returns_ordinals(self) -> None:
        first = gputil.getFirstAvailable(
            maxLoad=math.inf, maxMemory=math.inf, includeNan=True, cudaVisible=True
        )

        assert first == [0]

    def test_exclude_id_refers_to_ordinals(self) -> None:
        assert select_all(excludeID=[0], cudaVisible=True) == []

    def test_show_utilization_lists_visible_gpus(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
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
    @pytest.mark.parametrize("visible", [None, "1,0", f"{FAKE_UUIDS[1]},0"])
    def test_warns_for_mixed_gpus_referenced_by_index(
        self, monkeypatch: pytest.MonkeyPatch, visible: str | None
    ) -> None:
        if visible is not None:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)

        with pytest.warns(UserWarning, match="CUDA_DEVICE_ORDER=PCI_BUS_ID"):
            gputil.getGPUs(cudaVisible=True)

    @pytest.mark.usefixtures("mixed_gpus", "pci_bus_order")
    def test_silent_with_pci_bus_order(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gputil.getGPUs(cudaVisible=True)

    @pytest.mark.usefixtures("mixed_gpus")
    def test_silent_for_uuid_only_list(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(FAKE_UUIDS[::-1]))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gputil.getGPUs(cudaVisible=True)

    def test_silent_for_identical_gpus(self, fake_smi: SetSmiOutput) -> None:
        fake_smi(smi_output(smi_row(0), smi_row(1)))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gputil.getGPUs(cudaVisible=True)
