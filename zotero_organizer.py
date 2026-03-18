import os
import time
import shutil
from pathlib import Path
from dotenv import load_dotenv
from pyzotero import zotero
from google import genai
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

load_dotenv()

LIBRARY_ID   = os.getenv("ZOTERO_USER_ID")
ZOTERO_KEY   = os.getenv("ZOTERO_API_KEY")
GEMINI_KEY   = os.getenv("GEMINI_API_KEY")
WATCH_FOLDER = Path(os.getenv("WATCH_FOLDER", "~/ZoteroWatch")).expanduser()
POLL_INTERVAL = 120  # seconds between unfiled-item checks

GEMINI_MODEL = "gemini-2.5-flash"

WATCH_FOLDER.mkdir(parents=True, exist_ok=True)
zot    = zotero.Zotero(LIBRARY_ID, "user", ZOTERO_KEY)
gemini = genai.Client(api_key=GEMINI_KEY)


# ── Helpers ──────────────────────────────────────────────────────────────────

def get_collections() -> dict[str, str]:
    """Return {name: key} for every collection in the library."""
    return {c["data"]["name"]: c["key"] for c in zot.collections()}


def get_or_create_collection(name: str, cache: dict) -> str:
    """Return existing collection key or create a new one."""
    if name in cache:
        return cache[name]
    result = zot.create_collections([{"name": name}])
    key = result[0]["key"]
    cache[name] = key
    print(f"  [+] Created new collection: '{name}'")
    return key


def ask_claude(title: str, abstract: str, existing: list[str]) -> dict:
    """
    Ask Gemini to classify the paper and return:
      { "collection": str, "tags": [str, ...] }
    Retries automatically on rate-limit errors with exponential backoff.
    """
    import json
    col_list = "\n".join(f"- {c}" for c in existing) or "(none yet)"
    prompt = f"""You are organizing a research paper library.

Paper:
  Title: {title}
  Abstract: {abstract[:1000]}

Existing collections:
{col_list}

Task:
1. Pick the best existing collection above, OR suggest a concise new one (2–4 words, title case).
2. Suggest 3–6 short tags (lowercase, hyphenated if multi-word) that best describe topic, method, and field.

Reply with ONLY valid JSON, no markdown fences:
{{"collection": "...", "tags": ["...", "..."]}}"""

    wait = 60  # initial backoff in seconds
    for attempt in range(5):
        try:
            response = gemini.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )
            text = response.text.strip()
            # Strip markdown fences if Gemini adds them anyway
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            return json.loads(text.strip())
        except Exception as e:
            err = str(e)
            if "429" in err or "quota" in err.lower() or "rate" in err.lower():
                print(f"  [Rate limit] Waiting {wait}s before retry {attempt + 1}/5...")
                time.sleep(wait)
                wait = min(wait * 2, 600)  # exponential backoff, cap at 10 min
            else:
                raise
    raise RuntimeError("Gemini rate limit: max retries exceeded.")


def apply_classification(item: dict, classification: dict, col_cache: dict):
    """Add the item to the chosen collection and apply tags."""
    col_name = classification["collection"]
    tags     = classification.get("tags", [])

    col_key  = get_or_create_collection(col_name, col_cache)

    # Update collections
    current_cols = item["data"].get("collections", [])
    if col_key not in current_cols:
        item["data"]["collections"] = current_cols + [col_key]

    # Merge tags (preserve any existing ones)
    existing_tags = [t["tag"] for t in item["data"].get("tags", [])]
    new_tags = existing_tags + [t for t in tags if t not in existing_tags]
    item["data"]["tags"] = [{"tag": t} for t in new_tags]

    zot.update_item(item)
    print(f"  → Collection : {col_name}")
    print(f"  → Tags       : {', '.join(tags)}")


# ── Core processing ───────────────────────────────────────────────────────────

def process_item(item: dict, col_cache: dict):
    data     = item["data"]
    title    = data.get("title", "").strip()
    abstract = data.get("abstractNote", "").strip()

    if not title:
        return

    print(f"\nProcessing: {title[:70]}...")

    # Skip if already in a collection
    if data.get("collections"):
        print("  (already filed — skipping)")
        return

    try:
        result = ask_claude(title, abstract, list(col_cache.keys()))
        apply_classification(item, result, col_cache)
    except Exception as e:
        print(f"  [!] Error: {e}")


def process_unfiled():
    """Scan for any unfiled top-level items and classify them."""
    col_cache = get_collections()
    all_items = zot.everything(zot.top())
    unfiled   = [i for i in all_items
                 if not i["data"].get("collections")
                 and i["data"].get("itemType") != "attachment"]

    if not unfiled:
        print("  No unfiled items found.")
        return

    print(f"  Found {len(unfiled)} unfiled item(s).")
    for item in unfiled:
        process_item(item, col_cache)
        time.sleep(5)  # stay under 15 req/min free-tier limit


# ── Watchdog: PDF drop folder ─────────────────────────────────────────────────

class PDFDropHandler(FileSystemEventHandler):
    """Import any PDF dropped into WATCH_FOLDER into Zotero, then classify."""

    def on_created(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() != ".pdf":
            return

        time.sleep(1)  # wait for file write to finish
        print(f"\n[Watchdog] Detected: {path.name}")
        self._import_and_classify(path)

    def _import_and_classify(self, pdf_path: Path):
        try:
            # Upload the PDF as a standalone attachment, then retrieve it
            resp = zot.attachment_simple([str(pdf_path)])
            print(f"  Uploaded to Zotero. Response: {resp}")

            # Give Zotero a moment to index
            time.sleep(3)

            # Retrieve the most recently added item
            recent = zot.top(limit=1)
            if not recent:
                print("  Could not find newly added item.")
                return

            item = recent[0]
            col_cache = get_collections()
            process_item(item, col_cache)

            # Optionally move the file to a "processed" subfolder
            done_dir = WATCH_FOLDER / "processed"
            done_dir.mkdir(exist_ok=True)
            shutil.move(str(pdf_path), done_dir / pdf_path.name)
            print(f"  Moved to {done_dir / pdf_path.name}")

        except Exception as e:
            print(f"  [!] Import error: {e}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  Zotero Auto-Organizer")
    print(f"  Watching : {WATCH_FOLDER}")
    print(f"  Poll every {POLL_INTERVAL}s for unfiled items")
    print("=" * 55)

    # Start folder watchdog
    handler  = PDFDropHandler()
    observer = Observer()
    observer.schedule(handler, str(WATCH_FOLDER), recursive=False)
    observer.start()

    try:
        while True:
            print("\n[Poll] Checking for unfiled items...")
            process_unfiled()
            time.sleep(POLL_INTERVAL)
    except KeyboardInterrupt:
        print("\nStopping...")
        observer.stop()
    observer.join()


if __name__ == "__main__":
    main()