import json

from scout_agent.tools.jobs_api import search_jobs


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
        preview = {**posting, "description": posting["description"][:140] + "..."}
        print(f"--- Posting {idx} ---")
        print(json.dumps(preview, indent=2))


if __name__ == "__main__":
    main()
