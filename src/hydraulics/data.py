"""Download and load the ZeMA hydraulic data (CC BY 4.0, https://zenodo.org/records/1323611)."""

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "https://zenodo.org/records/1323611/files/data.zip"
MD5 = "ac0b28f34686660219c4e43417053f9e"

# Real sensors only. CE, CP and SE are calculated from the others, so we leave them out.
SENSORS = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1"]
LABELS = ["cooler", "valve", "pump", "accumulator", "unstable"]


def download(folder="data", url=URL, md5=MD5):
    """Download the zip file once and check that it is complete."""
    path = Path(folder) / "data.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(url, timeout=300)
        response.raise_for_status()
        if hashlib.md5(response.content).hexdigest() != md5:
            raise ValueError("The download is damaged or the file has changed (wrong checksum).")
        path.write_bytes(response.content)
    return path


def _read_table(archive, file_name):
    """Read one tab-separated file from the zip, in whichever folder it is."""
    member = next((m for m in archive.namelist() if Path(m).name.lower() == file_name.lower()), None)
    if member is None:
        raise FileNotFoundError(f"{file_name} is not in the zip file")
    return pd.read_csv(io.BytesIO(archive.read(member)), sep="\t", header=None, dtype="float32").to_numpy()


def load(zip_path, cache=True):
    """Return (signals, labels).

    signals: dict, sensor name -> array with one row per machine cycle (60 seconds)
    labels:  DataFrame with the condition of the four components in each cycle
    """
    zip_path = Path(zip_path)
    cache_path = zip_path.with_suffix(".npz")
    if cache and cache_path.exists():
        with np.load(cache_path) as stored:
            tables = {name: stored[name] for name in stored.files}
    else:
        with zipfile.ZipFile(zip_path) as archive:
            tables = {name: _read_table(archive, f"{name}.txt") for name in [*SENSORS, "profile"]}
        if cache:
            np.savez(cache_path, **tables)
    labels = pd.DataFrame(tables.pop("profile"), columns=LABELS).astype(int)
    if any(len(values) != len(labels) for values in tables.values()):
        raise ValueError("The sensor files and the profile have different numbers of cycles.")
    return tables, labels
