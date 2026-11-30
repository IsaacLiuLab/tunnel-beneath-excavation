"""Paths and file helpers of the repository: case inputs, measured data, archived finite element results, outputs."""
import csv
import io as _io
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")


def data_path(*parts):
    return os.path.join(DATA, *parts)


def load_json(*parts):
    """Read a JSON file below data/ (e.g. load_json("cases", "case01_zheng_test_A.json"))."""
    with open(data_path(*parts), encoding="utf-8") as f:
        return json.load(f)


def load_case(number):
    """Input parameters of Case `number` (1-18) from data/cases/."""
    folder = data_path("cases")
    for name in sorted(os.listdir(folder)):
        if name.startswith(f"case{number:02d}_") and name.endswith(".json"):
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(f"no input file for Case {number} in {folder}")


def read_csv(*parts):
    """Rows of a CSV file below data/ as dictionaries. Lines starting with '#' (source and unit notes) are skipped."""
    with open(data_path(*parts), encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    return list(csv.DictReader(_io.StringIO("".join(lines))))


def column(rows, name, cast=float):
    return [cast(r[name]) for r in rows]


class _Encoder(json.JSONEncoder):
    def default(self, o):
        try:
            import numpy as np
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, np.generic):
                return o.item()
        except ImportError:
            pass
        return super().default(o)


def save_results(name, values):
    """Write results/<name>.json. Scalar values quoted in the paper are kept at the top level of `values`."""
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(values, f, indent=1, cls=_Encoder)
    return path


def load_results(name):
    with open(os.path.join(RESULTS, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


