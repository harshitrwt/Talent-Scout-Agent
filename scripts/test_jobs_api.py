import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.scout_agent.tools.jobs_api import search_jobs  # noqa: E402


def main() -> None:
    results = search_jobs.invoke(
        {
            "title": "python",
            "location": "",
            "page": 1,
            "results_per_page": 5,
        }
    )

    if isinstance(results, str):
        print("Tool returned error:", results)
        return

    print(f"Fetched {len(results)} postings:\n")
    for idx, posting in enumerate(results, start=1):
        # Truncate description for readable terminal output.
        preview = {**posting, "description": posting["description"][:140] + "..."}
        print(f"--- Posting {idx} ---")
        print(json.dumps(preview, indent=2))


if __name__ == "__main__":
    main()
