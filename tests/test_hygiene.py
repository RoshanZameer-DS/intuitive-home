"""Nothing published may name a real company or carry tool credits. Terms are built from pieces so this file passes its own scan."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANNED = ["emi" + "rates", "eti" + "had", "qa" + "tar airways", "air " + "arabia", "load" + "share", "walld" + "orf",
          "greater " + "change", "co-authored" + "-by", "generated " + "with", "chat" + "gpt", "cla" + "ude", "built with " + "ai"]
SKIP = {".git", "lake", "lake_ml", "models", "__pycache__", ".pytest_cache", "scale_tmp"}


def test_no_company_names_or_tool_credits():
    hits = []
    for f in ROOT.rglob("*"):
        if f.is_dir() or SKIP & set(f.relative_to(ROOT).parts) or f.suffix not in {".py", ".md", ".json", ".txt", ".toml"}:
            continue
        text = f.read_text(encoding="utf-8", errors="ignore").lower()
        hits += [f"{f.relative_to(ROOT)}: {b}" for b in BANNED if b in text]
    assert not hits, hits
