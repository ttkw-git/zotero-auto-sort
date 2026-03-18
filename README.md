# Zotero Auto-Organizer

Automatically classifies and sorts papers in your Zotero library into collections using Google Gemini AI. Runs in the background, polls for new unfiled items, and periodically consolidates overlapping collections.

## Features

- **Auto-classification** — detects unfiled papers and assigns them to the best-matching collection
- **Batch processing** — classifies 8 papers per API call for consistent grouping
- **Semantic similarity** — uses text embeddings to match new collection suggestions against existing ones, preventing near-duplicate collections
- **Duplicate cleanup** — automatically merges collections with the same name on startup
- **Periodic consolidation** — every 10 polls, asks Gemini to suggest and execute collection merges
- **PDF watch folder** — drop a PDF into a folder and it gets imported into Zotero and classified automatically
- **Rate limit handling** — exponential backoff on Gemini API quota errors

## Requirements

- Python 3.10+
- A [Zotero](https://www.zotero.org/) account with API access
- A [Google AI Studio](https://aistudio.google.com/) account (free tier: 1,500 requests/day)

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/your-username/zotero-auto-sort.git
cd zotero-auto-sort
```

**2. Install dependencies**
```bash
pip install pyzotero google-genai python-dotenv watchdog
```

**3. Create a `.env` file** (copy from the example below — never commit this file)
```
ZOTERO_USER_ID=your_zotero_user_id
ZOTERO_API_KEY=your_zotero_api_key
GEMINI_API_KEY=your_gemini_api_key
WATCH_FOLDER=~/ZoteroWatch
```

**Getting your Zotero credentials:**
- User ID: [zotero.org/settings/keys](https://www.zotero.org/settings/keys)
- API Key: same page — create a key with read/write access to your library

**Getting your Gemini API key:**
- [aistudio.google.com](https://aistudio.google.com) → Get API Key

**4. Run**
```bash
python zotero_organizer.py
```

## Configuration

Edit these constants at the top of `zotero_organizer.py`:

| Variable | Default | Description |
|----------|---------|-------------|
| `POLL_INTERVAL` | `120` | Seconds between checks for unfiled items |
| `BATCH_SIZE` | `8` | Papers per Gemini classification call |
| `CONSOLIDATION_EVERY` | `10` | Run collection consolidation every N polls |
| `SEMANTIC_THRESHOLD` | `0.88` | Cosine similarity to reuse an existing collection |
| `STRING_THRESHOLD` | `0.82` | Fallback string similarity threshold |

## How it works

```
On startup:
  1. Merge duplicate collections (same name)
  2. Delete empty collections

Every poll (default: 2 min):
  1. Fetch all unfiled top-level items from Zotero API
  2. Send them to Gemini in batches of 8
  3. Assign each paper to the best-matching collection
  4. Apply descriptive tags

Every 10 polls (~20 min):
  1. Show Gemini all collections with paper counts
  2. Execute any suggested merges
  3. Clean up empty collections

PDF watch folder (continuous):
  - Any PDF dropped into WATCH_FOLDER is imported into Zotero and classified
```

## .env.example

```
ZOTERO_USER_ID=
ZOTERO_API_KEY=
GEMINI_API_KEY=
WATCH_FOLDER=~/ZoteroWatch
```
