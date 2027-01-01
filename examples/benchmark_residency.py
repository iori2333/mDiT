"""Compare consecutive requests with one mDiT server. See docs/residency.md."""

import argparse
import json
from pathlib import Path
import time

from resident_session import ResidentSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--models-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 42])
    parser.add_argument("requests", type=Path, nargs="+")
    args = parser.parse_args()
    with ResidentSession(args.exe, args.models_dir, args.output) as session:
        for source in args.requests:
            payload = json.loads(source.read_text(encoding="utf-8-sig"))
            for index, seed in enumerate(args.seeds):
                payload["params"]["seed"] = seed
                start = time.perf_counter()
                result = session.generate(payload)
                elapsed = time.perf_counter() - start
                assert result["seed"] == seed
                assert (args.output / result["filename"]).is_file()
                print(
                    json.dumps(
                        dict(
                            request=source.name,
                            index=index,
                            seed=seed,
                            wall_s=elapsed,
                            filename=result["filename"],
                            timings=result["timings"],
                        )
                    ),
                    flush=True,
                )
            session.unload()


if __name__ == "__main__":
    main()
