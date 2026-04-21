from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build_rows() -> list[dict[str, str]]:
    # Tiny, intentionally simple dataset with clear lexical cues.
    # Labels: tech, cooking, travel
    tech = [
        "I fixed a bug in the Python script and added unit tests.",
        "The server latency dropped after we enabled caching.",
        "Deploy the app with Docker and check the CI pipeline.",
        "I updated the React component and TypeScript types.",
        "The database query needs an index to speed up joins.",
        "We refactored the API to use async endpoints.",
        "The model training crashed due to an out of memory error.",
        "I reviewed the pull request and left code comments.",
        "The GPU driver update broke CUDA on my machine.",
        "We added logging and monitoring for the microservice.",
    ]

    cooking = [
        "Sauté onions in olive oil until they turn golden.",
        "Bake the bread at 220C until the crust is brown.",
        "Whisk eggs with sugar to make a fluffy batter.",
        "Simmer the tomato sauce with basil and garlic.",
        "I grilled salmon and served it with lemon.",
        "Chop the vegetables and add them to the soup pot.",
        "Marinate chicken with yogurt and spices overnight.",
        "Boil pasta until al dente, then toss with pesto.",
        "Roast potatoes with rosemary and sea salt.",
        "I made pancakes with maple syrup for breakfast.",
    ]

    travel = [
        "We booked a hotel near the old town and the museum.",
        "My flight was delayed, so I spent time at the airport lounge.",
        "Take the train to the coast and rent bicycles there.",
        "I packed a carry-on suitcase and my passport.",
        "The city tour included a cathedral and a river cruise.",
        "We hiked to the viewpoint and watched the sunset.",
        "I exchanged currency and bought a local SIM card.",
        "The itinerary has two nights in Rome and one in Florence.",
        "We found a quiet beach and went snorkeling.",
        "I used a map to navigate the metro system.",
    ]

    rows: list[dict[str, str]] = []
    rows += [{"text": t, "label": "tech"} for t in tech]
    rows += [{"text": t, "label": "cooking"} for t in cooking]
    rows += [{"text": t, "label": "travel"} for t in travel]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a tiny toy text dataset.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/toy.csv"),
        help="Output CSV path.",
    )
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(build_rows())
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
