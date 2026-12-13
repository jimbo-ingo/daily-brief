import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
from google import genai
from google.genai import types

SYDNEY_TZ = ZoneInfo("Australia/Sydney")
NOW = datetime.now(SYDNEY_TZ)
TODAY_STR = NOW.strftime("%Y-%m-%d")
DISPLAY_DATE = NOW.strftime("%A, %-d %B %Y")


def should_run() -> str:
    """Returns 'full', 'patch', or 'skip' based on Sydney time (handles DST)."""
    if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
        return "full"
    hour = NOW.hour
    if hour == 6:
        return "full"
    if hour == 8 and NOW.month in (10, 11, 12, 1, 2, 3, 4):
        return "patch"
    return "skip"


def fetch_remote_json(filename: str):
    """Optionally pulls existing sweep/market data from jimbo-ingo/Claude-slop."""
    url = f"https://raw.githubusercontent.com/jimbo-ingo/Claude-slop/main/data/{filename}"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def main():
    mode = should_run()
    if mode == "skip":
        print(f"Skipping run at Sydney hour {NOW.hour}:00")
        return

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    with open("data/watchlist.json", "r", encoding="utf-8") as f:
        watchlist = json.load(f)

    markets_raw = fetch_remote_json("markets.json")
    sources_raw = fetch_remote_json("sources.json")

    prompt = f"""
You are generating the Daily Finance & Economics Brief for {DISPLAY_DATE} (Sydney AEDT).
Mode: {mode} ('full' = complete morning edition; 'patch' = update US close market levels & passed Week Ahead outcomes).

Active Watchlist:
{json.dumps(watchlist.get("active", []), indent=2)}

Available Market Feed (if null, verify via Google Search):
{json.dumps(markets_raw)[:12000] if markets_raw else "None — use Google Search"}

Available Source Sweep (if null, search reputable primary/news sources via Google Search):
{json.dumps(sources_raw)[:25000] if sources_raw else "None — use Google Search"}

Rules:
- Australian English, Sydney time, AUD unless stated.
- Never fabricate numbers or tickers; mark unconfirmed values clearly.
- Every story card 'soWhat' must use a two-hop causal chain (Event -> Constraint/Bottleneck -> Non-obvious winner/loser).
- Return ONLY valid JSON with keys:
  date, displayDate, badge, freshnessMode ('close' or 'intraday'),
  topLine (array of 3 objects: {{bold, text}}),
  markets (array of 19 market objects matching group, name, level, change, dir, why, spark),
  calendar (array of upcoming/passed objects),
  sections (array of 10 sections: au-macro, us-macro, china, global, tech-ai, defence, energy, commodities, health, water),
  signalCards (array of 0-2 objects),
  edgeSignals (array of 5-12 objects).
"""

    response = client.models.generate_content(
        model="gemini-2.5-pro",
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.3,
        ),
    )

    text = response.text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    edition = json.loads(text)

    os.makedirs("data/editions", exist_ok=True)
    with open("data/today.json", "w", encoding="utf-8") as f:
        json.dump(edition, f, indent=2, ensure_ascii=False)
    with open(f"data/editions/{TODAY_STR}.json", "w", encoding="utf-8") as f:
        json.dump(edition, f, indent=2, ensure_ascii=False)

    # Send iPhone notification via ntfy.sh if configured
    ntfy_topic = os.environ.get("NTFY_TOPIC")
    if ntfy_topic:
        bullets = "\n".join(
            f"• {b.get('bold', '')} {b.get('text', '')}"
            for b in edition.get("topLine", [])[:3]
        )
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

    print(f"Published Daily Brief for {TODAY_STR} ({mode} mode).")


if __name__ == "__main__":
    main()
