"""
Build a self-contained static HTML bundle (dist/index.html) using @stlite/browser
so the Streamlit app runs directly in the browser on GitHub Pages without a backend.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIST_DIR = ROOT / "dist"

INCLUDE_FILES = [
    "demo_app.py",
    "demo_cli.py",
    "ui_components.py",
    "predictor.py",
    "model_loader.py",
    "preprocessing.py",
    "quality_gate.py",
    "risk_policy.py",
    "explainability.py",
    "audit_logger.py",
    "monitoring.py",
    "config_demo.json",
    "model_manifest.json",
    "README.md",
    "DEMO_RUN_REPORT.md",
    "RISK_POLICY.md",
    "MONITORING_PLAN.md",
    "FAILURE_MODES.md",
    ".streamlit/config.toml",
]


def collect_files() -> dict[str, str]:
    files: dict[str, str] = {}
    for rel_path in INCLUDE_FILES:
        full_path = ROOT / rel_path
        if full_path.is_file():
            files[rel_path] = full_path.read_text(encoding="utf-8")

    sample_dir = ROOT / "sample_data"
    if sample_dir.is_dir():
        for item in sorted(sample_dir.iterdir()):
            if item.is_file():
                files[f"sample_data/{item.name}"] = item.read_text(encoding="utf-8")

    return files


def build() -> None:
    files = collect_files()
    files_json = json.dumps(files, ensure_ascii=False).replace("</", "<\\/")

    html_content = f"""<!doctype html>
<html lang="vi">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no" />
    <title>DS317 — 3-Class Review Classification Demo</title>
    <link
      rel="stylesheet"
      href="https://cdn.jsdelivr.net/npm/@stlite/browser@1.12.3/build/stlite.css"
    />
    <style>
      html, body, #root {{
        margin: 0;
        padding: 0;
        height: 100%;
        width: 100%;
      }}
    </style>
  </head>
  <body>
    <div id="root"></div>
    <script type="module">
      import {{ mount }} from "https://cdn.jsdelivr.net/npm/@stlite/browser@1.12.3/build/stlite.js";

      mount(
        {{
          requirements: ["pandas"],
          entrypoint: "demo_app.py",
          files: {files_json},
        }},
        document.getElementById("root")
      );
    </script>
  </body>
</html>
"""

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    out_file = DIST_DIR / "index.html"
    out_file.write_text(html_content, encoding="utf-8")
    print(f"Built {out_file} with {len(files)} embedded files ({out_file.stat().st_size:,} bytes).")


if __name__ == "__main__":
    build()
