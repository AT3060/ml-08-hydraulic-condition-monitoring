import zipfile

import numpy as np
import pytest

from hydraulics import data


@pytest.fixture
def small_zip(tmp_path):
    """A tiny file in the same format as the original: 4 cycles, 3 values per sensor."""
    path = tmp_path / "data.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for number, sensor in enumerate(data.SENSORS):
            rows = [f"{number}.5\t{cycle}\t1.25" for cycle in range(4)]
            archive.writestr(f"folder/{sensor}.txt", "\n".join(rows))
        profile = ["3 100 0 130 1", "3 100 0 130 0", "20 73 1 90 0", "100 80 2 115 0"]
        archive.writestr("folder/profile.txt", "\n".join(row.replace(" ", "\t") for row in profile))
    return path


def test_load_reads_all_sensors_and_labels(small_zip):
    signals, labels = data.load(small_zip)
    assert list(signals) == data.SENSORS
    assert signals["PS2"].shape == (4, 3)
    assert signals["PS2"][3].tolist() == [1.5, 3.0, 1.25]
    assert labels["valve"].tolist() == [100, 100, 73, 80]


def test_cache_gives_the_same_result(small_zip):
    first, _ = data.load(small_zip)
    assert small_zip.with_suffix(".npz").exists()
    second, _ = data.load(small_zip)
    assert all(np.array_equal(first[name], second[name]) for name in first)


def test_download_rejects_a_damaged_file(tmp_path, monkeypatch):
    class Response:
        content = b"not the real file"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(data.requests, "get", lambda url, timeout: Response())
    with pytest.raises(ValueError, match="checksum"):
        data.download(tmp_path)
    assert not (tmp_path / "data.zip").exists()
