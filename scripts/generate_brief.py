import concurrent.futures
import json
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from google import genai
from google.genai import types

SYDNEY_TZ = ZoneInfo("Australia/Sydney")
NOW = datetime.now(SYDNEY_TZ)
TODAY_STR = NOW.strftime("%Y-%m-%d")
DISPLAY_DATE = NOW.strftime("%A, %-d %B %Y")
IS_SUNDAY = NOW.weekday() == 6
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
_SEARCH_DISABLED = threading.Event()
if os.environ.get("GEMINI_DISABLE_SEARCH", "").lower() in ("1", "true", "yes"):
    _SEARCH_DISABLED.set()

SECTION_META = [
    ("au-macro", "AU Macro", "Australian macro"),
    ("us-macro", "US Macro", "US macro"),
    ("china", "China", "China macro and politics"),
    ("global", "Global", "Global macro"),
    ("tech-ai", "Tech & AI", "Tech and AI"),
    ("defence", "Defence", "Defence, industry and geopolitics"),
    ("energy", "Energy", "Energy"),
    ("commodities", "Commodities", "Commodities"),
    ("health", "Health", "Health"),
    ("water", "Water", "Water"),
]

PASS1_BATCHES = [
    {
        "name": "macro",
        "label": "Macro (AU, US, China, Global)",
        "section_ids": ["au-macro", "us-macro", "china", "global"],
        "source_keys": {"au", "us", "china", "world", "all"},
    },
    {
        "name": "tech_defence",
        "label": "Tech & Defence",
        "section_ids": ["tech-ai", "defence"],
        "source_keys": {"tech", "defence", "all"},
    },
    {
        "name": "sector",
        "label": "Energy, Commodities, Health & Water",
        "section_ids": ["energy", "commodities", "health", "water"],
        "source_keys": {"energy", "commodities", "health", "water", "all"},
    },
]

MAINSTREAM_PUBLICATIONS = {
    "abc",
    "afr",
    "ap",
    "axios",
    "barrons",
    "bbc",
    "bloomberg",
    "business insider",
    "caixin",
    "cnbc",
    "cnn",
    "economic times",
    "economist",
    "forbes",
    "ft",
    "guardian",
    "marketwatch",
    "nikkei",
    "nikkei asia",
    "nyt",
    "reuters",
    "scmp",
    "smh",
    "sydney morning herald",
    "the australian",
    "the economist",
    "the guardian",
    "wsj",
    "yahoo finance",
}

SPECIALIST_TIERS = {"primary", "research", "expert"}
DEEP_READ_TIERS = {"research", "expert", "commentary"}

ACCESS_CANONICAL = {
    "free": "Free",
    "paywalled": "Paywalled",
    "nyt": "NYT",
    "apple news+": "Apple News+",
    "pressreader": "PressReader",
    "gmail": "Gmail",
}


def should_run(now: datetime | None = None, editions_dir: str = "data/editions") -> str:
    """Returns 'full', 'patch', or 'skip' based on Sydney time (DST-aware, idempotent across delayed/catch-up crons)."""
    if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
        req_mode = (os.environ.get("BRIEF_MODE") or "").strip().lower()
        if req_mode in ("full", "patch"):
            return req_mode
        if req_mode != "auto":
            return "full"

    dt = now or NOW
    today_str = dt.strftime("%Y-%m-%d")
    edition_path = Path(editions_dir) / f"{today_str}.json"
    already_published = edition_path.exists()
    already_patched = False
    if already_published:
        try:
            existing = json.loads(edition_path.read_text(encoding="utf-8"))
            already_patched = bool(existing.get("patchedAt")) or existing.get("badge") == "US Close Edition"
        except Exception:
            already_patched = False

    hour = dt.hour
    offset = dt.utcoffset()
    is_aedt = bool(offset and offset.total_seconds() == 11 * 3600)
    is_us_close_day = dt.weekday() in (1, 2, 3, 4, 5)  # Tue–Sat Sydney

    if not already_published:
        if hour >= 6:
            return "full"
        return "skip"

    if is_aedt and is_us_close_day and hour >= 8 and not already_patched:
        return "patch"
    return "skip"


def fetch_remote_json(filename: str, timeout: int = 15):
    """Pulls sweep/market/breadth data from jimbo-ingo/Claude-slop."""
    url = f"https://raw.githubusercontent.com/jimbo-ingo/Claude-slop/main/data/{filename}"
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200:
            return r.json()
        print(f"Warning: {filename} returned HTTP {r.status_code}")
    except Exception as exc:
        print(f"Warning: failed to fetch {filename}: {exc}")
    return None


def _iter_sources_list(sources_raw) -> list:
    if isinstance(sources_raw, dict):
        items = sources_raw.get("sources", [])
        return items if isinstance(items, list) else []
    if isinstance(sources_raw, list):
        return sources_raw
    return []


def slice_sources_for_batch(sources_raw, section_keys: set) -> list:
    """Losslessly extract all non-empty sources matching section_keys (zero char truncation)."""
    sliced = []
    for src in _iter_sources_list(sources_raw):
        sec_set = set(src.get("sections", []) or [])
        items = src.get("items") or []
        if not items or not (sec_set & section_keys):
            continue
        entry = {
            "name": src.get("name", ""),
            "sections": src.get("sections", []),
            "tier": src.get("tier", "news"),
            "access": src.get("access", "free"),
            "items": [
                {
                    k: it[k]
                    for k in ("title", "url", "published", "summary", "publisher", "code", "price_sensitive", "asx200")
                    if k in it and it[k] not in ("", None)
                }
                for it in items
            ],
        }
        note = src.get("note", "")
        if "podcast" in note.lower() or "special" in note.lower():
            entry["note"] = note
        sliced.append(entry)
    return sliced


def list_specialist_sources(sliced_sources: list) -> list[str]:
    """Return sorted unique names of primary/research/expert sources in this slice."""
    names = {
        s.get("name", "").strip()
        for s in sliced_sources
        if s.get("tier") in SPECIALIST_TIERS and s.get("name", "").strip()
    }
    return sorted(names)


def extract_deep_read_candidates(sources_raw) -> list:
    """Losslessly extract research notes, think tanks, expert newsletters, and podcasts for Pass 2."""
    candidates = []
    for src in _iter_sources_list(sources_raw):
        items = src.get("items") or []
        if not items:
            continue
        tier = src.get("tier", "")
        sections = set(src.get("sections", []) or [])
        text_hint = f"{src.get('name', '')} {src.get('note', '')}".lower()
        if tier in DEEP_READ_TIERS or "signals" in sections or "podcast" in text_hint:
            candidates.append(
                {
                    "name": src.get("name", ""),
                    "tier": tier,
                    "access": src.get("access", "free"),
                    "sections": src.get("sections", []),
                    "note": src.get("note", ""),
                    "items": [
                        {
                            k: it[k]
                            for k in ("title", "url", "published", "summary", "publisher")
                            if k in it and it[k] not in ("", None)
                        }
                        for it in items
                    ],
                }
            )
    return candidates


def sample_spark(history: list, target_len: int = 12) -> list[float]:
    """Evenly sample a history series to target_len points, preserving first and last."""
    vals = []
    for pt in history or []:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            v = pt[1]
        else:
            v = pt
        if isinstance(v, (int, float)):
            vals.append(round(float(v), 4))
    if len(vals) <= target_len:
        return vals
    idxs = [round(i * (len(vals) - 1) / (target_len - 1)) for i in range(target_len)]
    return [vals[i] for i in idxs]


def summarize_markets_feed(markets_raw) -> list:
    """Lossless compact summary of ALL markets in markets.json with 12-point sparks."""
    if not isinstance(markets_raw, dict):
        return []
    out = []
    for m in markets_raw.get("markets", []) or []:
        out.append(
            {
                "key": m.get("key"),
                "name": m.get("name"),
                "group": m.get("group"),
                "level": m.get("level"),
                "prev": m.get("prev"),
                "chg": m.get("chg"),
                "chg_type": m.get("chg_type"),
                "dec": m.get("dec"),
                "last_date": m.get("last_date"),
                "status": m.get("status"),
                "spark": sample_spark(m.get("history", []), 12),
            }
        )
    return out


def _market_lookup_key(name: str) -> str:
    s = re.sub(r"\s*\([^)]*\)", "", name or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def backfill_market_sparks(markets_list: list, markets_raw) -> list:
    """Ensure every market has a valid spark array, backfilling from markets.json when needed."""
    if not isinstance(markets_list, list):
        return []
    spark_map = {}
    if isinstance(markets_raw, dict):
        for m in markets_raw.get("markets", []) or []:
            sp = sample_spark(m.get("history", []), 12)
            if len(sp) >= 2:
                if m.get("name"):
                    spark_map[m["name"].strip().lower()] = sp
                    spark_map[_market_lookup_key(m["name"])] = sp
                if m.get("key"):
                    spark_map[str(m["key"]).strip().lower()] = sp

    for m in markets_list:
        if not isinstance(m, dict):
            continue
        sp = m.get("spark")
        has_valid_spark = isinstance(sp, list) and len(sp) >= 2 and all(isinstance(x, (int, float)) for x in sp)
        if not has_valid_spark:
            name_low = (m.get("name") or "").strip().lower()
            fallback = spark_map.get(name_low) or spark_map.get(_market_lookup_key(name_low))
            if fallback:
                m["spark"] = fallback
    return markets_list


def normalize_access(access: str) -> str:
    raw = (access or "").strip()
    if not raw:
        return "Free"
    return ACCESS_CANONICAL.get(raw.lower(), raw)


def normalize_publication(name: str) -> str:
    """Normalize publication variants (e.g. 'Reuters business (via Google News)') to canonical names."""
    s = (name or "").strip().lower()
    if not s:
        return ""
    s = re.sub(r"\s*\(via [^)]*\)", "", s).strip()
    s = s.replace("&amp;", "&")
    # Strip trailing feed descriptors
    for suffix in (
        " finance and economics",
        " markets headlines",
        " business headlines",
        " press releases",
        " china politics",
        " china economy",
        " headlines",
        " speeches",
        " technology",
        " business",
        " markets",
        " economy",
        " politics",
        " newsroom",
        " insights",
        " press centre",
        " news",
        " blog",
    ):
        if s.endswith(suffix) and len(s) > len(suffix) + 1:
            s = s[: -len(suffix)].strip()

    aliases = {
        "financial times": "ft",
        "the financial times": "ft",
        "ft": "ft",
        "wall street journal": "wsj",
        "the wall street journal": "wsj",
        "wsj": "wsj",
        "new york times": "nyt",
        "the new york times": "nyt",
        "nyt": "nyt",
        "australian financial review": "afr",
        "the australian financial review": "afr",
        "afr": "afr",
        "reuters": "reuters",
        "bloomberg": "bloomberg",
        "south china morning post": "scmp",
        "scmp": "scmp",
        "associated press": "ap",
        "ap": "ap",
        "reserve bank of australia": "rba",
        "rba": "rba",
        "australian bureau of statistics": "abs",
        "abs": "abs",
        "federal reserve": "federal reserve",
        "the fed": "federal reserve",
        "economic times (india)": "economic times",
        "economic times": "economic times",
        "the economist": "economist",
        "economist": "economist",
        "the guardian": "guardian",
        "guardian": "guardian",
        "sydney morning herald": "smh",
        "the sydney morning herald": "smh",
        "smh": "smh",
        "lowy institute, the interpreter": "lowy institute",
        "the interpreter": "lowy institute",
        "lowy institute": "lowy institute",
        "aspi the strategist": "aspi",
        "aspi": "aspi",
        "csis": "csis",
        "imf": "imf",
        "bis publications": "bis",
        "bis": "bis",
    }
    return aliases.get(s, s)


def build_source_tier_map(sources_raw) -> dict[str, str]:
    tier_map = {}
    for src in _iter_sources_list(sources_raw):
        norm = normalize_publication(src.get("name", ""))
        tier = src.get("tier", "")
        if norm and tier:
            tier_map[norm] = tier
    return tier_map


def is_specialist_source(source_name: str, tier_map: dict[str, str]) -> bool:
    norm = normalize_publication(source_name)
    if not norm:
        return False
    if tier_map.get(norm) in SPECIALIST_TIERS:
        return True
    return norm not in MAINSTREAM_PUBLICATIONS


def _dedupe_id(candidate: str, fallback: str, seen_ids: set[str]) -> str:
    base = re.sub(r"[^a-zA-Z0-9_-]+", "-", (candidate or "").strip()).strip("-")
    if not base:
        base = fallback
    uid = base
    n = 2
    while uid in seen_ids:
        uid = f"{base}-{n}"
        n += 1
    seen_ids.add(uid)
    return uid


def enforce_section_diversity(
    section: dict,
    tier_map: dict[str, str],
    max_per_pub: int = 2,
    global_seen_ids: set[str] | None = None,
) -> tuple[dict, dict]:
    """
    Enforce <= max_per_pub links per publication across cards + quickHits in a section,
    normalize access badges, guarantee unique IDs, and report specialist quick-hit counts.
    """
    sec_id = section.get("id", "section")
    seen_ids = global_seen_ids if global_seen_ids is not None else set()
    pub_counts: dict[str, int] = {}

    kept_cards = []
    dropped_cards = 0
    for idx, card in enumerate(section.get("cards") or [], start=1):
        if not isinstance(card, dict):
            continue
        raw_source = (card.get("source") or "").strip()
        source_name = re.sub(r"\s*\(via [^)]*\)", "", raw_source).strip()
        norm_pub = normalize_publication(source_name) or f"__anon_card_{idx}"
        if pub_counts.get(norm_pub, 0) >= max_per_pub:
            dropped_cards += 1
            continue
        pub_counts[norm_pub] = pub_counts.get(norm_pub, 0) + 1
        cleaned = dict(card)
        if source_name:
            cleaned["source"] = source_name
        cleaned["id"] = _dedupe_id(card.get("id", ""), f"{sec_id}-c{len(kept_cards) + 1}", seen_ids)
        cleaned["access"] = normalize_access(card.get("access", "Free"))
        kept_cards.append(cleaned)

    kept_qh = []
    dropped_qh = 0
    for idx, qh in enumerate(section.get("quickHits") or [], start=1):
        if not isinstance(qh, dict):
            continue
        raw_source = (qh.get("source") or "").strip()
        source_name = re.sub(r"\s*\(via [^)]*\)", "", raw_source).strip()
        norm_pub = normalize_publication(source_name) or f"__anon_qh_{idx}"
        if pub_counts.get(norm_pub, 0) >= max_per_pub:
            dropped_qh += 1
            continue
        pub_counts[norm_pub] = pub_counts.get(norm_pub, 0) + 1
        cleaned = dict(qh)
        if source_name:
            cleaned["source"] = source_name
        cleaned["id"] = _dedupe_id(qh.get("id", ""), f"qh-{sec_id}-{len(kept_qh) + 1}", seen_ids)
        cleaned["access"] = normalize_access(qh.get("access", "Free"))
        kept_qh.append(cleaned)

    specialist_qh = sum(1 for q in kept_qh if is_specialist_source(q.get("source", ""), tier_map))
    unique_pubs = len({normalize_publication(x.get("source", "")) for x in (kept_cards + kept_qh) if x.get("source")})

    out = dict(section)
    out["cards"] = kept_cards
    out["quickHits"] = kept_qh

    stats = {
        "id": sec_id,
        "cards": len(kept_cards),
        "quick_hits": len(kept_qh),
        "dropped_cards": dropped_cards,
        "dropped_qh": dropped_qh,
        "specialist_qh": specialist_qh,
        "unique_pubs": unique_pubs,
    }
    return out, stats


def extract_json(text: str):
    """Parse JSON from Gemini output even if wrapped in markdown fences or surrounding prose."""
    if not text or not text.strip():
        raise ValueError("Empty response text from Gemini")
    raw = text.strip()

    # 1. Direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # 2. Extract from markdown code fences
    fence_matches = re.findall(r"```(?:json)?\s*\n([\s\S]*?)\n?```", raw, flags=re.IGNORECASE)
    for block in fence_matches:
        try:
            return json.loads(block.strip())
        except json.JSONDecodeError:
            continue

    # 3. Scan for valid JSON object/array with raw_decode
    decoder = json.JSONDecoder()
    for i, ch in enumerate(raw):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(raw, i)
                return obj
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not extract valid JSON from response: {raw[:240]}...")


def call_gemini_json(client, prompt: str, label: str, retries: int = 3):
    """Call Gemini with Google Search grounding (no JSON MIME mode), falling back without search on 429/tier block."""
    last_err = None
    use_search = not _SEARCH_DISABLED.is_set()
    fell_back_from_search = False
    attempt = 0
    while attempt <= retries:
        cfg_kwargs = {"temperature": 0.3}
        if use_search:
            cfg_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            result = extract_json(response.text or "")
            if fell_back_from_search:
                _SEARCH_DISABLED.set()
            return result
        except Exception as exc:
            last_err = exc
            err_low = str(exc).lower()
            if "404" in err_low and "not_found" in err_low:
                raise RuntimeError(f"[{label}] model {GEMINI_MODEL} not found: {exc}") from exc
            if use_search and (
                "429" in err_low
                or "resource_exhausted" in err_low
                or (
                    any(k in err_low for k in ("google_search", "grounding", "search"))
                    and any(k in err_low for k in ("400", "403", "not available", "permission", "quota", "unsupported"))
                )
            ):
                print(
                    f"[{label}] Google Search grounding hit 429/tier limit (Gemini 3.x Free Tier has 0 Search grounding quota); "
                    "retrying without search tool using full sources/markets/breadth feeds..."
                )
                use_search = False
                fell_back_from_search = True
                continue
            attempt += 1
            if attempt <= retries:
                wait_s = (15 * attempt) if ("429" in err_low or "resource_exhausted" in err_low) else (3 * attempt)
                print(f"[{label}] attempt {attempt} failed ({exc}); retrying in {wait_s}s...")
                time.sleep(wait_s)
    raise RuntimeError(f"[{label}] failed after {retries + 1} attempts: {last_err}")


def build_pass1_prompt(batch: dict, sliced_sources: list) -> str:
    sec_specs = [
        {"id": sid, "spyLabel": spy, "title": title}
        for sid, spy, title in SECTION_META
        if sid in batch["section_ids"]
    ]
    specialists = list_specialist_sources(sliced_sources)
    sources_json_str = json.dumps(sliced_sources, ensure_ascii=False) if sliced_sources else "None — use Google Search"

    return f"""
You are generating the section content for the Daily Finance & Economics Brief for {DISPLAY_DATE} (Sydney time).
Batch: {batch["label"]}

Target Sections (output ALL of these in exact order):
{json.dumps(sec_specs, indent=2)}

Available Specialist / Primary / Think-Tank / Research Sources in this slice (prioritise these alongside Google Search):
{json.dumps(specialists, ensure_ascii=False)}

Full Untruncated Source Sweep for this Batch (every item in relevant sections of sources.json):
{sources_json_str}

Instructions & Quality Rules:
1. Grounding & Accuracy:
   - Use Australian English, Sydney time (AEDT/AEST), and AUD unless stated otherwise.
   - Use BOTH the full source sweep above AND Google Search grounding (for breaking updates, official primary releases, or specialist trade press missing from the sweep).
   - Never fabricate numbers, dates, tickers, quotes, or URLs. Use real canonical article URLs from the sweep or Google Search results.
2. Depth per Section:
   - Unless a section is genuinely quiet after checking both the source sweep and Google Search, output:
     * **3–4 full story cards** in `cards`
     * **5–10 "Also worth a look" links** in `quickHits`
   - Every card `soWhat` MUST be a two-hop causal chain: `Event -> Constraint/Bottleneck -> Non-obvious winner/loser`.
3. Strict Source Diversity Rules (MANDATORY):
   - Cap ANY single publication to **at most 2 links total per section** across `cards` + `quickHits` combined (e.g., max 2 Reuters, max 2 FT, max 2 Bloomberg, max 2 WSJ, max 2 AFR per section).
   - Use clean canonical publication names in `source` (e.g. `FT`, `Reuters`, `AFR`, `WSJ`, `NYT`, `Bloomberg`, `RBA`, `Federal Reserve`, `Lowy Institute`, `SemiAnalysis`, `ASPI`, `Carbon Brief`, `Doomberg`, `TrendForce`, `War on the Rocks`).
   - Require **at least 2 non-mainstream / specialist sources** (trade press, regulators/central banks, think tanks, bank research, expert newsletters) inside **every section's `quickHits`**.
4. Access labels:
   - Set `access` to one of: `"Free"`, `"Paywalled"`, `"NYT"`, `"Apple News+"`, `"PressReader"`, `"Gmail"`.

Return ONLY valid JSON (no markdown commentary outside JSON) matching this exact schema:
{{
  "sections": [
    {{
      "id": "{batch['section_ids'][0]}",
      "spyLabel": "...",
      "title": "...",
      "summary": "2-3 sentence synthesis of the biggest structural moves in this section.",
      "cards": [
        {{
          "id": "{batch['section_ids'][0]}-1",
          "headline": "Sharp, concrete headline",
          "body": "2-4 sentence factual summary with exact numbers and context.",
          "theme": "Short theme label",
          "source": "Canonical Publication Name",
          "access": "Free",
          "url": "https://...",
          "soWhat": "Event -> Constraint/Bottleneck -> Non-obvious winner/loser."
        }}
      ],
      "quickHits": [
        {{
          "id": "qh-{batch['section_ids'][0]}-1",
          "text": "Concise 1-sentence factual takeaway with why it matters.",
          "source": "Canonical Publication Name",
          "access": "Free",
          "url": "https://..."
        }}
      ]
    }}
  ]
}}
"""


def run_pass1_parallel(client, sources_raw, tier_map: dict[str, str]) -> list[dict]:
    """Run the 3 Pass 1 Gemini section batches in parallel and merge into canonical 10-section order."""
    batch_slices = {}
    for batch in PASS1_BATCHES:
        sliced = slice_sources_for_batch(sources_raw, batch["source_keys"])
        item_count = sum(len(s.get("items", [])) for s in sliced)
        print(f"Pass 1 slice [{batch['name']}]: {len(sliced)} non-empty sources, {item_count} items ({len(json.dumps(sliced))} chars)")
        batch_slices[batch["name"]] = sliced

    raw_sections_by_id: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        future_map = {
            executor.submit(
                call_gemini_json,
                client,
                build_pass1_prompt(batch, batch_slices[batch["name"]]),
                f"Pass1:{batch['name']}",
            ): batch
            for batch in PASS1_BATCHES
        }
        for future in concurrent.futures.as_completed(future_map):
            batch = future_map[future]
            result = future.result()
            secs = result.get("sections", []) if isinstance(result, dict) else result
            if not isinstance(secs, list):
                raise ValueError(f"Pass1:{batch['name']} returned invalid sections payload")
            for sec in secs:
                if isinstance(sec, dict) and sec.get("id"):
                    raw_sections_by_id[sec["id"]] = sec

    merged = []
    global_seen_ids: set[str] = set()
    for sid, spy_label, title in SECTION_META:
        sec = raw_sections_by_id.get(sid)
        if not sec:
            print(f"Warning: section '{sid}' missing from Pass 1 output; inserting empty shell.")
            sec = {"id": sid, "spyLabel": spy_label, "title": title, "summary": "", "cards": [], "quickHits": []}
        else:
            sec = dict(sec)
            sec["id"] = sid
            sec.setdefault("spyLabel", spy_label)
            sec.setdefault("title", title)
        cleaned, stats = enforce_section_diversity(sec, tier_map, max_per_pub=2, global_seen_ids=global_seen_ids)
        merged.append(cleaned)
        warn = ""
        if stats["quick_hits"] >= 2 and stats["specialist_qh"] < 2:
            warn = " [LOW SPECIALIST QH]"
        print(
            f"  Section [{sid:11s}]: {stats['cards']} cards, {stats['quick_hits']} quickHits "
            f"(specialist_qh={stats['specialist_qh']}, unique_pubs={stats['unique_pubs']}, "
            f"dropped={stats['dropped_cards']}+{stats['dropped_qh']}){warn}"
        )

    return merged


def build_pass2_prompt(
    mode: str,
    sections: list[dict],
    watchlist: dict,
    markets_summary: list,
    breadth_raw,
    deep_candidates: list,
) -> str:
    compact_sections = [
        {
            "id": s.get("id"),
            "title": s.get("title"),
            "summary": s.get("summary"),
            "cards": [
                {
                    "headline": c.get("headline"),
                    "body": c.get("body"),
                    "theme": c.get("theme"),
                    "source": c.get("source"),
                    "url": c.get("url"),
                    "soWhat": c.get("soWhat"),
                }
                for c in (s.get("cards") or [])
            ],
            "quickHits": [
                {"text": q.get("text"), "source": q.get("source"), "url": q.get("url")}
                for q in (s.get("quickHits") or [])
            ],
        }
        for s in sections
    ]

    if breadth_raw:
        breadth_block = (
            "Live Market Breadth (from breadth.json — do NOT rewrite these numbers; use them to inform Top Line & Edge Signals):\n"
            + json.dumps(breadth_raw, ensure_ascii=False)
        )
        breadth_output_rule = 'Do NOT emit a "breadth" key (Python will attach the verified breadth.json payload verbatim).'
    else:
        breadth_block = "Live Market Breadth: Unavailable (breadth.json failed to fetch) — use Google Search to assemble ASX 200 breadth & theme ETF moves."
        breadth_output_rule = (
            'Include a "breadth" object with keys: asx_date, asx_count, advancers, decliners, '
            'asx_top (list of {code, name, sector, level, chg}), asx_bottom (list of {code, name, sector, level, chg}), '
            'highs, lows, sectors (list of {name, count, chg, m1, m3}), '
            'themes (list of {name, ticker, level, date, chg, m1, m3}), source.'
        )

    sunday_instruction = (
        'Today is Sunday — set badge to "Sunday Review" and include "sundayReview": {"summary": "...", "pushback": "..."} synthesizing the week in review and the strongest anti-confirmation-bias pushback against the Active Watchlist.'
        if IS_SUNDAY
        else 'Set badge to "Daily Edition" (or "US Close Edition" in patch mode) and set "sundayReview": null.'
    )

    return f"""
You are performing Pass 2 (Cross-Asset Synthesis, Signals, Markets, Calendar & Deep Reads) for the Daily Brief on {DISPLAY_DATE} (Sydney time).
Mode: {mode}

Pass 1 Sections (already generated):
{json.dumps(compact_sections, ensure_ascii=False)}

Active & Dormant Watchlist:
{json.dumps(watchlist, ensure_ascii=False)}

Markets Feed (if empty, verify all 19-20 markets via Google Search):
{json.dumps(markets_summary, ensure_ascii=False) if markets_summary else "None — use Google Search"}

{breadth_block}

Deep-Read & Podcast Candidates (research notes, think tanks, expert newsletters, podcasts from sources.json — also supplement with Google Search if needed):
{json.dumps(deep_candidates, ensure_ascii=False) if deep_candidates else "None — use Google Search"}

Rules:
- Australian English, Sydney time, AUD unless stated. Never fabricate numbers, tickers, or URLs.
- {sunday_instruction}
- {breadth_output_rule}
- `topLine`: array of exactly 3 objects `{{"bold": "Short punchy lead:", "text": "1-2 sentence synthesis"}}` capturing the 3 highest-signal cross-section takeaways today.
- `markets`: array of 19-20 market objects across groups `Australia` (3: ASX 200, AUD/USD, AU 10Y Yield), `US` (5: S&P 500, Nasdaq Composite, US 10Y Yield, US Dollar (DXY), VIX), `Asia` (4: Nikkei 225, Hang Seng, CSI 300, USD/CNY), `Europe` (3: Stoxx 600, FTSE 100, EUR/USD), `Commodities` (4: Gold, Brent Crude, Copper, Iron Ore 62% — or 3 if iron ore unavailable), `Crypto` (1: Bitcoin). Each object: `group, name, level, intradayLevel (optional), change, dir ('up'|'down'|'flat'), why, spark` (array of 8-12 numbers).
- `calendar`: rolling 14-day list of `upcoming` and `passed` macro/central-bank/earnings catalysts (`type`, `date`, `event`, `why`, `consensus`, and for `passed`: `outcome`, `surprise`, `url`, `source`).
- `deepReads`: array of **3–5** standout research notes, think-tank papers, expert newsletters, or podcast episodes (`id` starting with `dr-`, `title`, `source`, `type` in `["Research Note", "Think Tank", "Podcast", "Newsletter"]`, `access`, `url`, `takeaway`). Pick genuinely high-signal analytical pieces, NOT generic wire news.
- `signalCards`: array of **0–2** high-conviction second-order themes (12m–5y) not already stale in `watchlist`, each with: `id` (starting `sig-`), `theme`, `title`, `strength` (`Emerging`|`Building`), `horizon`, `signal`, `twoHop`, `pricedIn`, `basket` (array of `{{"label": "...", "type": "winner"|"loser"}}`), `confirm`, `kill`, `url`.
- `edgeSignals`: array of **5–12** early one-line radar signals (`id` starting `edge-`, `cat`, `color` in `["blue","purple","green","orange","red"]`, `text`), explicitly incorporating any striking ASX 200 / Theme ETF breadth divergences from `breadth.json`.

Return ONLY valid JSON with keys:
date ("{TODAY_STR}"), displayDate ("{DISPLAY_DATE}"), badge, freshnessMode ("close" or "intraday"),
topLine, markets, calendar, deepReads, signalCards, edgeSignals, sundayReview{"" if breadth_raw else ", breadth"}.
"""


def _sanitize_pass2_items(edition: dict) -> dict:
    seen_ids = set()
    for sec in edition.get("sections", []) or []:
        for c in sec.get("cards") or []:
            if c.get("id"):
                seen_ids.add(c["id"])
        for q in sec.get("quickHits") or []:
            if q.get("id"):
                seen_ids.add(q["id"])

    cleaned_dr = []
    for idx, dr in enumerate(edition.get("deepReads") or [], start=1):
        if not isinstance(dr, dict):
            continue
        item = dict(dr)
        raw_id = item.get("id", "")
        if not raw_id.startswith("dr-"):
            raw_id = f"dr-{raw_id}" if raw_id else f"dr-{idx}"
        item["id"] = _dedupe_id(raw_id, f"dr-{idx}", seen_ids)
        item["access"] = normalize_access(item.get("access", "Free"))
        cleaned_dr.append(item)
    edition["deepReads"] = cleaned_dr

    cleaned_sigs = []
    for idx, sig in enumerate(edition.get("signalCards") or [], start=1):
        if not isinstance(sig, dict):
            continue
        item = dict(sig)
        raw_id = item.get("id", "")
        if not raw_id.startswith("sig-"):
            raw_id = f"sig-{raw_id}" if raw_id else f"sig-{idx}"
        item["id"] = _dedupe_id(raw_id, f"sig-{idx}", seen_ids)
        cleaned_sigs.append(item)
    edition["signalCards"] = cleaned_sigs

    cleaned_edges = []
    for idx, edge in enumerate(edition.get("edgeSignals") or [], start=1):
        if not isinstance(edge, dict):
            continue
        item = dict(edge)
        raw_id = item.get("id", "")
        if not raw_id.startswith("edge-"):
            raw_id = f"edge-{raw_id}" if raw_id else f"edge-{idx}"
        item["id"] = _dedupe_id(raw_id, f"edge-{idx}", seen_ids)
        cleaned_edges.append(item)
    edition["edgeSignals"] = cleaned_edges

    return edition


def run_pass2(
    client,
    mode: str,
    sections: list[dict],
    watchlist: dict,
    markets_raw,
    breadth_raw,
    sources_raw,
) -> dict:
    markets_summary = summarize_markets_feed(markets_raw)
    deep_candidates = extract_deep_read_candidates(sources_raw)
    print(
        f"Pass 2 context: {len(sections)} sections, {len(markets_summary)} markets, "
        f"{len(deep_candidates)} deep-read sources, breadth={'live' if breadth_raw else 'search-fallback'}"
    )

    prompt = build_pass2_prompt(mode, sections, watchlist, markets_summary, breadth_raw, deep_candidates)
    pass2 = call_gemini_json(client, prompt, "Pass2")
    if not isinstance(pass2, dict):
        raise ValueError("Pass 2 did not return a JSON object")

    edition = {
        "date": TODAY_STR,
        "displayDate": DISPLAY_DATE,
        "badge": pass2.get("badge") or ("Sunday Review" if IS_SUNDAY else "Daily Edition"),
        "freshnessMode": pass2.get("freshnessMode") if pass2.get("freshnessMode") in ("close", "intraday") else "close",
        "topLine": pass2.get("topLine") or [],
        "markets": backfill_market_sparks(pass2.get("markets") or [], markets_raw),
        "breadth": breadth_raw if breadth_raw else (pass2.get("breadth") or {}),
        "calendar": pass2.get("calendar") or [],
        "sections": sections,
        "deepReads": pass2.get("deepReads") or [],
        "signalCards": pass2.get("signalCards") or [],
        "edgeSignals": pass2.get("edgeSignals") or [],
    }
    if pass2.get("sundayReview"):
        edition["sundayReview"] = pass2["sundayReview"]

    return _sanitize_pass2_items(edition)


def run_patch_update(client, existing_edition: dict, markets_raw, breadth_raw) -> dict:
    """Fast 8:25am US Close patch preserving Pass 1 sections/deepReads while refreshing markets & calendar."""
    markets_summary = summarize_markets_feed(markets_raw)
    prompt = f"""
You are patching the {DISPLAY_DATE} Daily Brief for the 8:25am AEDT US Close update.
Update ONLY market levels, freshly passed US calendar event outcomes, and topLine if US close changed the story.

Existing Top Line:
{json.dumps(existing_edition.get("topLine", []), ensure_ascii=False)}

Existing Calendar:
{json.dumps(existing_edition.get("calendar", []), ensure_ascii=False)}

Updated Markets Feed (if empty, verify via Google Search):
{json.dumps(markets_summary, ensure_ascii=False) if markets_summary else "None — use Google Search"}

Return ONLY valid JSON with keys:
badge ("US Close Edition"), freshnessMode ("close"), topLine (array of 3 {{bold, text}}),
markets (updated array of market objects), calendar (updated array).
"""
    patch = call_gemini_json(client, prompt, "PatchUpdate")
    updated = dict(existing_edition)
    updated["date"] = TODAY_STR
    updated["displayDate"] = DISPLAY_DATE
    updated["badge"] = patch.get("badge") or "US Close Edition"
    updated["freshnessMode"] = "close"
    updated["patchedAt"] = NOW.isoformat(timespec="seconds")
    if patch.get("topLine"):
        updated["topLine"] = patch["topLine"]
    if patch.get("markets"):
        updated["markets"] = backfill_market_sparks(patch["markets"], markets_raw)
    if patch.get("calendar"):
        updated["calendar"] = patch["calendar"]
    if breadth_raw:
        updated["breadth"] = breadth_raw
    return updated


def build_edition_summary(edition: dict) -> str:
    """Create a concise 1-sentence archive summary from topLine bullets."""
    parts = []
    for item in edition.get("topLine") or []:
        if not isinstance(item, dict):
            continue
        bold = (item.get("bold") or "").strip().rstrip(":")
        text = (item.get("text") or "").strip()
        snippet = bold if bold else text
        if snippet:
            parts.append(snippet)
    joined = "; ".join(parts[:3])
    if len(joined) > 220:
        joined = joined[:217].rsplit(" ", 1)[0] + "…"
    return joined or (edition.get("displayDate") or "")


def update_archive_index(
    edition: dict,
    archive_path: str = "data/archive.json",
    editions_dir: str = "data/editions",
):
    """Maintain data/archive.json index of past editions sorted newest-first."""
    by_id: dict[str, dict] = {}

    arch_file = Path(archive_path)
    if arch_file.exists():
        try:
            raw = json.loads(arch_file.read_text(encoding="utf-8"))
            entries = raw.get("editions", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            for entry in entries:
                if isinstance(entry, dict) and entry.get("id"):
                    by_id[entry["id"]] = entry
        except Exception as exc:
            print(f"Warning: could not read existing {archive_path}: {exc}")

    ed_dir = Path(editions_dir)
    if ed_dir.exists():
        for path in sorted(ed_dir.glob("*.json")):
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.stem):
                continue
            try:
                ed = json.loads(path.read_text(encoding="utf-8"))
                ed_id = ed.get("date") or path.stem
                by_id[ed_id] = {
                    "id": ed_id,
                    "date": ed.get("displayDate") or ed_id,
                    "badge": ed.get("badge") or "Daily Edition",
                    "file": f"data/editions/{path.name}",
                    "summary": build_edition_summary(ed),
                }
            except Exception as exc:
                print(f"Warning: skipping unreadable edition {path}: {exc}")

    ed_id = edition.get("date") or TODAY_STR
    by_id[ed_id] = {
        "id": ed_id,
        "date": edition.get("displayDate") or DISPLAY_DATE,
        "badge": edition.get("badge") or "Daily Edition",
        "file": f"data/editions/{ed_id}.json",
        "summary": build_edition_summary(edition),
    }

    sorted_editions = sorted(by_id.values(), key=lambda e: e.get("id", ""), reverse=True)
    payload = {
        "updatedAt": NOW.isoformat(timespec="seconds"),
        "editions": sorted_editions,
    }
    arch_file.parent.mkdir(parents=True, exist_ok=True)
    arch_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {archive_path} with {len(sorted_editions)} editions.")
    return payload


def send_ntfy_notification(edition: dict):
    ntfy_topic = os.environ.get("NTFY_TOPIC")
    if not ntfy_topic:
        return
    bullets = "\n".join(
        f"• {b.get('bold', '')} {b.get('text', '')}".strip()
        for b in (edition.get("topLine") or [])[:3]
    )
    try:
        requests.post(
            f"https://ntfy.sh/{ntfy_topic}",
            data=bullets.encode("utf-8"),
            headers={
                "Title": f"Daily Brief — {DISPLAY_DATE}",
                "Click": "https://jimbo-ingo.github.io/daily-brief/",
                "Tags": "chart_with_upwards_trend",
            },
            timeout=10,
        )
    except Exception as exc:
        print(f"Warning: ntfy notification failed: {exc}")


def main():
    mode = should_run()
    if mode == "skip":
        print(f"Skipping run at Sydney hour {NOW.hour}:00")
        return

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    with open("data/watchlist.json", "r", encoding="utf-8") as f:
        watchlist = json.load(f)

    print(f"Running Daily Brief ({mode} mode) with model {GEMINI_MODEL}...")
    markets_raw = fetch_remote_json("markets.json")
    sources_raw = fetch_remote_json("sources.json")
    breadth_raw = fetch_remote_json("breadth.json")

    existing_today = None
    if mode == "patch" and os.path.exists("data/today.json"):
        try:
            with open("data/today.json", "r", encoding="utf-8") as f:
                candidate = json.load(f)
            if candidate.get("date") == TODAY_STR and candidate.get("sections"):
                existing_today = candidate
        except Exception as exc:
            print(f"Warning: could not load today.json for patch ({exc}); running full generation.")

    if existing_today:
        edition = run_patch_update(client, existing_today, markets_raw, breadth_raw)
    else:
        tier_map = build_source_tier_map(sources_raw)
        sections = run_pass1_parallel(client, sources_raw, tier_map)
        edition = run_pass2(client, mode, sections, watchlist, markets_raw, breadth_raw, sources_raw)

    os.makedirs("data/editions", exist_ok=True)
    with open("data/today.json", "w", encoding="utf-8") as f:
        json.dump(edition, f, indent=2, ensure_ascii=False)
    with open(f"data/editions/{TODAY_STR}.json", "w", encoding="utf-8") as f:
        json.dump(edition, f, indent=2, ensure_ascii=False)

    update_archive_index(edition)
    send_ntfy_notification(edition)
    print(f"Published Daily Brief for {TODAY_STR} ({mode} mode).")


if __name__ == "__main__":
    main()
