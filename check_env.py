"""Checks your whole workbench and tells you exactly what to fix.
Run from the course folder:  python check_env.py
Works on a laptop and in GitHub Codespaces.
"""
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
results = []


def check(name, ok, detail="", fix=""):
    results.append(ok)
    print(f"{'OK ' if ok else 'FIX'}  {name:<34} {detail}")
    if not ok and fix:
        print(f"      -> {fix}")


def run(cmd):
    try:
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


print("=== 1. Python ===")
v = sys.version_info
check("Python 3.11 or newer", v >= (3, 11), f"{v.major}.{v.minor}.{v.micro}", "Install Python 3.12 or 3.13")
in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
check("Virtual environment active", in_venv, sys.prefix if in_venv else "",
      "Run  source .venv/bin/activate  (Codespaces, Mac, Linux) or  .venv\\Scripts\\activate  (Windows)")

print("=== 2. Packages ===")
for pkg, mod in [("openai", "openai"), ("python-dotenv", "dotenv"), ("pydantic", "pydantic"), ("requests", "requests"),
                 ("pytest", "pytest"), ("pandas", "pandas"), ("fastapi", "fastapi"), ("uvicorn", "uvicorn")]:
    try:
        importlib.import_module(mod)
        check(pkg, True, "installed")
    except Exception:
        check(pkg, False, "missing", "pip install -r requirements.txt")

print("=== 3. Git and GitHub ===")
git = shutil.which("git")
check("Git installed", bool(git), run(["git", "--version"]) if git else "", "Install Git, then reopen the terminal")
name, email = run(["git", "config", "user.name"]), run(["git", "config", "user.email"])
check("Git name and email set", bool(name and email), f"{name} <{email}>" if name else "",
      'git config --global user.name "Your Name"  and  git config --global user.email "you@example.com"')
check("Folder is a Git repo", (ROOT / ".git").exists(), "", "git init")
remote = run(["git", "remote", "get-url", "origin"])
check("GitHub remote connected", "github.com" in remote, remote, "git remote add origin https://github.com/YOU/ankur-ai.git")
ignore = (ROOT / ".gitignore").read_text() if (ROOT / ".gitignore").exists() else ""
tracked = run(["git", "ls-files", ".env"])
check(".env protected from GitHub", ".env" in ignore and not tracked, "",
      "Make sure .gitignore contains .env; if .env was committed: git rm --cached .env, then rotate your key")

print("=== 4. Key and provider ===")
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
key = os.getenv("GROQ_API_KEY", "").strip()
if provider == "groq":
    good = key.startswith("gsk_") and not key.startswith("gsk_your")
    check("GROQ_API_KEY", good, f"{key[:4]}...{key[-3:]}" if good else "",
          "Add the Codespaces secret GROQ_API_KEY (step 1.4) and reload, or put it in .env")
else:
    check("LLM_PROVIDER", provider == "ollama", provider, "Use groq or ollama")

print("=== 5. Live AI call ===")
try:
    sys.path.insert(0, str(ROOT))
    import llm

    text, usage, model = llm.chat([{"role": "user", "content": "Reply with the single word READY."}], temperature=0, max_tokens=300)
    check("Model answers", "READY" in text.upper(), f"{model}: {text.strip()[:30]}", "See the troubleshooting table")
except SystemExit as e:
    check("Model answers", False, str(e), "Fix the key first")
except Exception as e:
    check("Model answers", False, type(e).__name__ + ": " + str(e)[:80], "See the troubleshooting table")

ok, total = sum(results), len(results)
print(f"\nRESULT: {ok}/{total} checks OK")
if ok == total:
    print("READY")
