"""Write non-secret account configuration and Kaggle metadata."""
import argparse
import json
from pathlib import Path
import re
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle-user", required=True)
    parser.add_argument("--github-user", required=True)
    parser.add_argument("--docker-user", required=True)
    parser.add_argument("--app-url", required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    for name in (args.kaggle_user, args.github_user, args.docker_user):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name.startswith("YOUR_"):
            parser.error("Provide real account usernames, not tokens or placeholders")
    url = urlparse(args.app_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password:
        parser.error("--app-url must be an HTTP(S) URL without credentials")
    if not 1024 <= args.port < 65535:
        parser.error("--port must be between 1024 and 65534")
    settings = json.loads((ROOT / "config/deployment.example.json").read_text())
    settings.update(kaggle_username=args.kaggle_user, github_username=args.github_user,
                    dockerhub_username=args.docker_user, app_url=args.app_url.rstrip("/"), app_port=args.port)
    (ROOT / "config/deployment.json").write_text(json.dumps(settings, indent=2) + "\n")
    path = ROOT / "kaggle/kernel-metadata.json"
    metadata = json.loads(path.read_text())
    metadata["id"] = f"{args.kaggle_user}/{settings['kernel_slug']}"
    metadata["dataset_sources"] = ["dansbecker/food-101"] + [
        f"{args.kaggle_user}/{settings[key]}" for key in ("batch_dataset_slug", "checkpoint_dataset_slug")
    ]
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    print("Wrote config/deployment.json and kaggle/kernel-metadata.json (no secrets).")


if __name__ == "__main__":
    main()
