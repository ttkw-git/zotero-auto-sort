import os
import math
import time
import json
import shutil
from pathlib import Path
from difflib import SequenceMatcher
from dotenv import load_dotenv
from pyzotero import zotero
from google import genai
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

load_dotenv()

LIBRARY_ID    = os.getenv("ZOTERO_USER_ID")
ZOTERO_KEY    = os.getenv("ZOTERO_API_KEY")
GEMINI_KEY    = os.getenv("GEMINI_API_KEY")
WATCH_FOLDER  = Path(os.getenv("WATCH_FOLDER", "~/ZoteroWatch")).expanduser()
POLL_INTERVAL = 120   # seconds between unfiled-item checks
BATCH_SIZE    = 8     # papers per classification request
CONSOLIDATION_EVERY = 10  # run consolidation every N polls

GEMINI_MODEL     = "gemini-2.5-flash"
EMBEDDING_MODEL  = "text-embedding-004"
SEMANTIC_THRESHOLD  = 0.88   # cosine similarity to reuse existing collection
STRING_THRESHOLD    = 0.82   # fallback string similarity threshold

WATCH_FOLDER.mkdir(parents=True, exist_ok=True)
zot    = zotero.Zotero(LIBRARY_ID, "user", ZOTERO_KEY)
gemini = genai.Client(api_key=GEMINI_KEY)

# In-memory embedding cache: {collection_name: [float, ...]}
_embedding_cache: dict[str, list[float]] = {}


# ── Helpers ──────────────────────────────────────────────────────────────────

def get_collections() -> dict[str, str]:
    """
    Return {name: key} for every collection in the library.
    If duplicate names exist, merge them into one immediately.
    """
    all_cols = zot.collections()

    # Group by name to detect duplicates
    by_name: dict[str, list] = {}
    for c in all_cols:
        name = c["data"]["name"]
        by_name.setdefault(name, []).append(c)

    cache: dict[str, str] = {}
    for name, cols in by_name.items():
        if len(cols) == 1:
            cache[name] = cols[0]["key"]
            continue

        # Multiple collections with the same name — merge into the first one
        keep   = cols[0]
        others = cols[1:]
        print(f"  [Dedup] '{name}' has {len(cols)} copies — merging...")
        for dup in others:
            items = [i for i in zot.collection_items(dup["key"])
                     if not i["data"].get("parentItem")]
            for item in items:
                c_list = item["data"].get("collections", [])
                if dup["key"] in c_list:
                    c_list.remove(dup["key"])
                if keep["key"] not in c_list:
                    c_list.append(keep["key"])
                item["data"]["collections"] = c_list
                zot.update_item(item)
            zot.delete_collection(dup)
            _embedding_cache.pop(name, None)
        cache[name] = keep["key"]

    return cache


def _cosine(a: list[float], b: list[float]) -> float:
    dot   = sum(x * y for x, y in zip(a, b))
    norm  = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return dot / norm if norm else 0.0


def _get_embedding(text: str) -> list[float] | None:
    """Return embedding vector for text, or None on failure."""
    try:
        resp = gemini.models.embed_content(model=EMBEDDING_MODEL, contents=text)
        return resp.embeddings[0].values
    except Exception as e:
        print(f"  [Embed] Warning: {e}")
        return None


def _collection_embedding(name: str) -> list[float] | None:
    """Return cached embedding for a collection name."""
    if name not in _embedding_cache:
        vec = _get_embedding(name)
        if vec:
            _embedding_cache[name] = vec
    return _embedding_cache.get(name)


def find_similar_collection(name: str, cache: dict) -> str | None:
    """
    Find the closest existing collection using semantic (embedding) similarity,
    falling back to string similarity if embeddings are unavailable.
    """
    if not cache:
        return None

    # ── Semantic similarity ───────────────────────────────────────────────────
    name_vec = _get_embedding(name)
    if name_vec:
        best_name, best_score = None, 0.0
        for existing in cache:
            vec = _collection_embedding(existing)
            if vec:
                score = _cosine(name_vec, vec)
                if score > best_score:
                    best_name, best_score = existing, score
        if best_score >= SEMANTIC_THRESHOLD:
            return best_name

    # ── String similarity fallback ────────────────────────────────────────────
    best_name, best_score = None, 0.0
    name_lower = name.lower()
    for existing in cache:
        score = SequenceMatcher(None, name_lower, existing.lower()).ratio()
        if score > best_score:
            best_name, best_score = existing, score
    return best_name if best_score >= STRING_THRESHOLD else None


def get_or_create_collection(name: str, cache: dict) -> str:
    """Return existing collection key (or a semantically similar one), or create a new one."""
    if name in cache:
        return cache[name]
    similar = find_similar_collection(name, cache)
    if similar:
        print(f"  [~] Mapped '{name}' → existing '{similar}'")
        return cache[similar]
    result = zot.create_collections([{"name": name}])
    key = result[0]["key"]
    cache[name] = key
    print(f"  [+] Created new collection: '{name}'")
    return key


def cleanup_empty_collections():
    """Delete any collections that contain zero items."""
    collections = zot.collections()
    deleted = 0
    for col in collections:
        key  = col["key"]
        name = col["data"]["name"]
        if len(zot.collection_items(key)) == 0:
            zot.delete_collection(col)
            _embedding_cache.pop(name, None)
            print(f"  [-] Deleted empty collection: '{name}'")
            deleted += 1
    if deleted:
        print(f"  Cleaned up {deleted} empty collection(s).")
    return deleted


# ── LLM calls ─────────────────────────────────────────────────────────────────

def _call_gemini(prompt: str) -> str:
    """Call Gemini with exponential backoff on rate/server errors."""
    wait = 15
    for attempt in range(5):
        try:
            response = gemini.models.generate_content(model=GEMINI_MODEL, contents=prompt)
            text = response.text.strip()
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            return text.strip()
        except Exception as e:
            err = str(e)
            if any(x in err for x in ("429", "503")) or \
               any(x in err.lower() for x in ("quota", "rate", "unavailable", "overloaded")):
                print(f"  [Rate limit] Waiting {wait}s before retry {attempt + 1}/5...")
                time.sleep(wait)
                wait = min(wait * 2, 600)
            else:
                raise
    raise RuntimeError("Gemini rate limit: max retries exceeded.")


def classify_batch(items: list[dict], existing: list[str]) -> list[dict]:
    """
    Classify a batch of papers in one Gemini call.
    Returns list of {collection, tags} aligned to input items (fallback to empty on parse error).
    """
    col_list = "\n".join(f"- {c}" for c in existing) or "(none yet)"
    papers_block = ""
    for i, item in enumerate(items):
        data = item["data"]
        title    = data.get("title", "").strip()
        abstract = data.get("abstractNote", "")[:800].strip()
        papers_block += f"\n[{i}] Title: {title}\n    Abstract: {abstract}\n"

    prompt = f"""You are organizing a research paper library. Classify each paper below.

Existing collections:
{col_list}

Papers:
{papers_block}
Rules (follow strictly):
1. ALWAYS prefer an existing collection — even if the match is only approximate.
2. Only suggest a NEW collection name if absolutely NO existing collection is even remotely related.
3. New collection names must be 2–4 words, title case, broad topic (not a narrow subtopic).
4. Suggest 3–5 short tags per paper (lowercase, hyphenated if multi-word).

Reply with ONLY a valid JSON array, no markdown fences, one entry per paper in order:
[{{"index": 0, "collection": "...", "tags": ["...", "..."]}}, ...]"""

    text = _call_gemini(prompt)
    try:
        results = json.loads(text)
        # Sort by index and return just collection+tags
        results.sort(key=lambda r: r.get("index", 0))
        return [{"collection": r["collection"], "tags": r.get("tags", [])} for r in results]
    except Exception as e:
        print(f"  [!] Batch parse error: {e} — falling back to per-item classification")
        return []


def classify_single(title: str, abstract: str, existing: list[str]) -> dict:
    """Classify a single paper (fallback when batch fails)."""
    col_list = "\n".join(f"- {c}" for c in existing) or "(none yet)"
    prompt = f"""You are organizing a research paper library. Keep the number of collections small.

Paper:
  Title: {title}
  Abstract: {abstract[:1000]}

Existing collections:
{col_list}

Rules (follow strictly):
1. ALWAYS prefer an existing collection — even if the match is only approximate.
2. Only suggest a NEW collection name if absolutely NO existing collection is even remotely related.
3. New collection names must be 2–4 words, title case, broad topic (not a narrow subtopic).
4. Suggest 3–5 short tags (lowercase, hyphenated if multi-word).

Reply with ONLY valid JSON, no markdown fences:
{{"collection": "...", "tags": ["...", "..."]}}"""

    return json.loads(_call_gemini(prompt))


# ── Consolidation ─────────────────────────────────────────────────────────────

def consolidate_collections():
    """
    Ask Gemini to suggest collection merges, then execute them.
    Runs every CONSOLIDATION_EVERY polls.
    """
    collections = zot.collections()
    if len(collections) < 4:
        return  # too few to bother

    print("\n[Consolidate] Reviewing collections for merges...")

    col_summary = []
    col_map = {}  # name → full collection object
    for col in collections:
        name  = col["data"]["name"]
        count = len(zot.collection_items(col["key"]))
        col_summary.append(f"- {name} ({count} papers)")
        col_map[name] = col

    prompt = f"""You are tidying a research library. Review these collections and suggest merges to reduce overlap.

Collections:
{chr(10).join(col_summary)}

Rules:
1. Only suggest merging collections that clearly cover the same topic or one is a subset of the other.
2. The "keep" collection should be the broader or more populated one.
3. Do NOT suggest merging genuinely distinct research areas.
4. Suggest at most 5 merges.

Reply with ONLY a valid JSON array (empty array [] if no merges are needed), no markdown fences:
[{{"keep": "Broader Collection", "merge": "Redundant Collection"}}, ...]"""

    text = _call_gemini(prompt)
    try:
        merges = json.loads(text)
    except Exception as e:
        print(f"  [!] Consolidation parse error: {e}")
        return

    if not merges:
        print("  No merges suggested.")
        return

    col_cache = get_collections()
    for m in merges:
        keep_name  = m.get("keep", "")
        merge_name = m.get("merge", "")
        if not keep_name or not merge_name:
            continue
        if keep_name not in col_map or merge_name not in col_map:
            print(f"  [!] Skipping unknown collection in merge: '{keep_name}' / '{merge_name}'")
            continue

        keep_key  = col_cache[keep_name]
        merge_col = col_map[merge_name]
        all_items = zot.collection_items(merge_col["key"])
        # Only top-level items can be assigned to collections
        items = [i for i in all_items if not i["data"].get("parentItem")]

        print(f"  [Merge] '{merge_name}' → '{keep_name}' ({len(items)} items)")
        for item in items:
            cols = item["data"].get("collections", [])
            if merge_col["key"] in cols:
                cols.remove(merge_col["key"])
            if keep_key not in cols:
                cols.append(keep_key)
            item["data"]["collections"] = cols
            zot.update_item(item)

        zot.delete_collection(merge_col)
        _embedding_cache.pop(merge_name, None)
        print(f"  [-] Deleted merged collection: '{merge_name}'")


# ── Core processing ───────────────────────────────────────────────────────────

def apply_classification(item: dict, classification: dict, col_cache: dict):
    """Add the item to the chosen collection and apply tags."""
    col_name = classification["collection"]
    tags     = classification.get("tags", [])
    col_key  = get_or_create_collection(col_name, col_cache)

    current_cols  = item["data"].get("collections", [])
    if col_key not in current_cols:
        item["data"]["collections"] = current_cols + [col_key]

    existing_tags = [t["tag"] for t in item["data"].get("tags", [])]
    new_tags = existing_tags + [t for t in tags if t not in existing_tags]
    item["data"]["tags"] = [{"tag": t} for t in new_tags]

    zot.update_item(item)
    print(f"  → Collection : {col_name}")
    print(f"  → Tags       : {', '.join(tags)}")


def process_unfiled():
    """Scan for unfiled items and classify them in batches."""
    col_cache = get_collections()
    all_items = zot.everything(zot.top())
    unfiled   = [i for i in all_items
                 if not i["data"].get("collections")
                 and i["data"].get("itemType") != "attachment"
                 and i["data"].get("title", "").strip()]

    if not unfiled:
        print("  No unfiled items found.")
        return

    print(f"  Found {len(unfiled)} unfiled item(s). Processing in batches of {BATCH_SIZE}...")

    for batch_start in range(0, len(unfiled), BATCH_SIZE):
        batch = unfiled[batch_start: batch_start + BATCH_SIZE]
        titles = [i["data"].get("title", "")[:60] for i in batch]
        print(f"\n  Batch {batch_start // BATCH_SIZE + 1}: {titles}")

        results = classify_batch(batch, list(col_cache.keys()))

        if len(results) == len(batch):
            for item, classification in zip(batch, results):
                print(f"\nProcessing: {item['data'].get('title', '')[:70]}...")
                try:
                    apply_classification(item, classification, col_cache)
                except Exception as e:
                    print(f"  [!] Error applying: {e}")
        else:
            # Batch failed — fall back to one-by-one
            for item in batch:
                data     = item["data"]
                title    = data.get("title", "").strip()
                abstract = data.get("abstractNote", "").strip()
                print(f"\nProcessing (solo): {title[:70]}...")
                try:
                    result = classify_single(title, abstract, list(col_cache.keys()))
                    apply_classification(item, result, col_cache)
                except Exception as e:
                    print(f"  [!] Error: {e}")
                time.sleep(5)

        time.sleep(5)  # brief pause between batches


# ── Watchdog: PDF drop folder ─────────────────────────────────────────────────

class PDFDropHandler(FileSystemEventHandler):
    """Import any PDF dropped into WATCH_FOLDER into Zotero, then classify."""

    def on_created(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() != ".pdf":
            return
        time.sleep(1)
        print(f"\n[Watchdog] Detected: {path.name}")
        self._import_and_classify(path)

    def _import_and_classify(self, pdf_path: Path):
        try:
            resp = zot.attachment_simple([str(pdf_path)])
            print(f"  Uploaded to Zotero. Response: {resp}")
            time.sleep(3)

            recent = zot.top(limit=1)
            if not recent:
                print("  Could not find newly added item.")
                return

            item      = recent[0]
            col_cache = get_collections()
            data      = item["data"]
            title     = data.get("title", "").strip()
            abstract  = data.get("abstractNote", "").strip()

            result = classify_single(title, abstract, list(col_cache.keys()))
            apply_classification(item, result, col_cache)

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
    print(f"  Poll every {POLL_INTERVAL}s | Batch size: {BATCH_SIZE}")
    print(f"  Consolidation every {CONSOLIDATION_EVERY} polls")
    print("=" * 55)

    handler  = PDFDropHandler()
    observer = Observer()
    observer.schedule(handler, str(WATCH_FOLDER), recursive=False)
    observer.start()

    print("\n[Cleanup] Removing empty collections...")
    cleanup_empty_collections()

    poll_count = 0
    try:
        while True:
            poll_count += 1
            print(f"\n[Poll #{poll_count}] Checking for unfiled items...")
            process_unfiled()

            if poll_count % CONSOLIDATION_EVERY == 0:
                consolidate_collections()
                cleanup_empty_collections()

            time.sleep(POLL_INTERVAL)
    except KeyboardInterrupt:
        print("\nStopping...")
        observer.stop()
    observer.join()


if __name__ == "__main__":
    main()
