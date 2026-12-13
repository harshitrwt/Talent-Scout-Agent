import json
from pathlib import Path

_CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "jobs_api"


def main() -> None:
    files = sorted(_CACHE_DIR.glob("adzuna_*.json")) if _CACHE_DIR.exists() else []
    if not files:
        print(f"No cached Adzuna files found in {_CACHE_DIR}.")
        return

    data = json.loads(files[0].read_text(encoding="utf-8"))
    items = data.get("results", data) if isinstance(data, dict) else data
    if not items:
        print(f"{files[0].name} is empty.")
        return

    first = items[0]
    print(f"File: {files[0].name} ({len(items)} items)")
    print("Keys of first cached Adzuna item:")
    print(sorted(first.keys()))
    if "salary_is_predicted" in first:
        print("salary_is_predicted:", repr(first["salary_is_predicted"]))


if __name__ == "__main__":
    main()
