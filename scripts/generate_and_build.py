import base64
import datetime
import html
import json
import os
import re
from pathlib import Path

import feedparser
import markdown
import requests

ACCOUNT_ID = os.environ["CLOUDFLARE_ACCOUNT_ID"]
API_TOKEN = os.environ["CLOUDFLARE_API_TOKEN"]

TEXT_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell"

RSS_FEEDS = [
    "https://techcrunch.com/category/artificial-intelligence/feed/",
    "https://huggingface.co/blog/feed.xml",
    "https://openai.com/news/rss.xml",
    "https://blog.google/technology/ai/rss/",
]

DATA_DIR = Path("data")
POSTS_DIR = Path("posts")
SITE_DIR = Path("site")
HISTORY_FILE = DATA_DIR / "used_topics.json"


def cf_headers() -> dict:
    return {"Authorization": f"Bearer {API_TOKEN}", "Content-Type": "application/json"}


def cf_llm(prompt: str, max_tokens: int = 2048) -> str:
    url = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/{TEXT_MODEL}"
    payload = {
        "messages": [
            {"role": "system", "content": "You are a clear, accurate technology journalist writing for an AI blog."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
    }
    resp = requests.post(url, headers=cf_headers(), json=payload, timeout=120)
    resp.raise_for_status()
    return str(resp.json()["result"]["response"]).strip()


def cf_image(prompt: str, out_path: Path) -> None:
    url = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/{IMAGE_MODEL}"
    payload = {"prompt": prompt[:1800], "steps": 8}
    resp = requests.post(url, headers=cf_headers(), json=payload, timeout=120)
    resp.raise_for_status()
    b64_img = resp.json()["result"]["image"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(base64.b64decode(b64_img))


def clean_llm_markdown(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:markdown|md)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def load_used_links() -> set[str]:
    if HISTORY_FILE.exists():
        return set(json.loads(HISTORY_FILE.read_text(encoding="utf-8")))
    return set()


def save_used_links(links: set[str]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(sorted(links), indent=2), encoding="utf-8")


def fetch_articles(used_links: set[str]) -> list[dict]:
    items = []
    for feed_url in RSS_FEEDS:
        feed = feedparser.parse(feed_url)
        for entry in feed.entries[:5]:
            link = entry.get("link", "")
            if link and link not in used_links:
                items.append({
                    "title": entry.get("title", "").strip(),
                    "link": link,
                    "summary": re.sub(r"<[^>]+>", "", entry.get("summary", ""))[:500].strip(),
                })
    return items


def get_image_prompts(title: str, summary: str) -> list[str]:
    prompt = (
        f"Write 3 distinct, high-quality visual prompts for a modern tech magazine article titled '{title}'.\n"
        f"Context: {summary}\n"
        f"Style rules for every prompt: crisp editorial photography or sleek 3D isometric tech render, "
        f"clean composition, soft cinematic studio lighting, sharp focus, strictly NO text, NO words, NO letters, NO logos.\n"
        f'Return ONLY a JSON array of 3 strings: ["cover visual", "inline visual 1", "inline visual 2"].'
    )
    raw = cf_llm(prompt, max_tokens=450)
    try:
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        prompts = json.loads(match.group(0)) if match else []
        if len(prompts) >= 3:
            return [str(p) for p in prompts[:3]]
    except Exception:
        pass
    return [
        f"Sleek modern 3D isometric tech illustration representing {title}, clean studio lighting, sharp focus, no text, no letters",
        f"Editorial photography of a futuristic AI research workstation inspired by {title}, natural lighting, shallow depth of field, no text",
        f"Minimalist abstract glass and light neural network concept art for {title}, crisp high-resolution render, no text",
    ]


def insert_html_images(body_html: str, slug: str) -> str:
    img1 = f'<figure><img src="../images/{slug}/inline-1.jpg" alt="AI topic visual 1"></figure>'
    img2 = f'<figure><img src="../images/{slug}/inline-2.jpg" alt="AI topic visual 2"></figure>'
    parts = re.split(r"(?=<h2\b)", body_html)
    if len(parts) >= 4:
        parts[2] = parts[2] + img1
        parts[3] = parts[3] + img2
        return "".join(parts)
    return body_html + img1 + img2


def generate_new_post() -> None:
    print("1/5 Fetching latest AI news from RSS feeds...")
    used_links = load_used_links()
    articles = fetch_articles(used_links)
    if not articles:
        print("No new articles found; skipping generation.")
        return

    print(f"2/5 Picking the top story out of {len(articles)} articles...")
    headlines = "\n".join(f"{i}. {a['title']} — {a['summary']}" for i, a in enumerate(articles))
    pick_raw = cf_llm(
        "Pick the single most important AI news story below for a weekly blog. Reply ONLY with the integer index.\n\n"
        + headlines,
        max_tokens=20,
    )
    idx_match = re.search(r"\d+", pick_raw)
    idx = int(idx_match.group()) if idx_match and int(idx_match.group()) < len(articles) else 0
    chosen = articles[idx]
    print(f"    Selected: {chosen['title']}")

    print("3/5 Writing the blog post with Llama 3.3...")
    raw_md = cf_llm(
        f"Write a clear, engaging 700-900 word blog post in Markdown about this AI news:\n"
        f"Title: {chosen['title']}\nSource: {chosen['link']}\nSummary: {chosen['summary']}\n\n"
        f"Rules:\n"
        f"- Return plain Markdown only (do NOT wrap in ```markdown code fences, do NOT include a top H1 title).\n"
        f"- Use these exact H2 headings: ## What Happened, ## Why It Matters, ## Technical Breakdown, ## What to Watch Next.\n"
        f"- Include a clickable credit link to the source URL at the end.\n"
        f"- Stick strictly to facts in the summary; do not invent statistics."
    )
    blog_md = clean_llm_markdown(raw_md)

    today = datetime.date.today().isoformat()
    slug = f"{today}-{slugify(chosen['title'])}"
    img_dir = SITE_DIR / "images" / slug

    print("4/5 Generating 3 high-detail images with FLUX.1-schnell (8 steps)...")
    img_prompts = get_image_prompts(chosen["title"], chosen["summary"])
    img_files = ["cover.jpg", "inline-1.jpg", "inline-2.jpg"]
    for i, (prompt_text, filename) in enumerate(zip(img_prompts, img_files), start=1):
        print(f"    Generating image {i}/3 ({filename})...")
        cf_image(prompt_text, img_dir / filename)

    POSTS_DIR.mkdir(parents=True, exist_ok=True)
    post_record = {
        "slug": slug,
        "title": chosen["title"],
        "date": today,
        "summary": chosen["summary"][:200],
        "source_url": chosen["link"],
        "cover_image": f"images/{slug}/cover.jpg",
        "markdown": blog_md,
    }
    (POSTS_DIR / f"{slug}.json").write_text(json.dumps(post_record, indent=2), encoding="utf-8")

    used_links.add(chosen["link"])
    save_used_links(used_links)
    print(f"    Saved post data: posts/{slug}.json")


PAGE_CSS = """
body { font-family: system-ui, -apple-system, sans-serif; line-height: 1.75; max-width: 780px; margin: 0 auto; padding: 2rem 1.25rem; color: #1f2937; background: #f9fafb; }
header { border-bottom: 1px solid #e5e7eb; padding-bottom: 1rem; margin-bottom: 2rem; }
header a { text-decoration: none; color: #111827; font-weight: 700; font-size: 1.5rem; }
.card { background: #fff; border: 1px solid #e5e7eb; border-radius: 12px; overflow: hidden; margin-bottom: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }
.card img { width: 100%; height: 280px; object-fit: cover; display: block; }
article img { width: 100%; height: auto; display: block; border-radius: 10px; margin: 1.5rem 0; box-shadow: 0 4px 12px rgba(0,0,0,0.08); }
figure { margin: 1.5rem 0; }
.card-body { padding: 1.25rem; }
.date { color: #6b7280; font-size: 0.9rem; }
h1 { line-height: 1.25; margin-bottom: 0.5rem; }
h2 { margin-top: 2rem; color: #111827; }
a { color: #2563eb; }
"""


def build_site() -> None:
    print("5/5 Building HTML website in site/...")
    posts_out = SITE_DIR / "posts"
    posts_out.mkdir(parents=True, exist_ok=True)

    posts = []
    for path in sorted(POSTS_DIR.glob("*.json"), reverse=True):
        posts.append(json.loads(path.read_text(encoding="utf-8")))

    for p in posts:
        body_html = markdown.markdown(p["markdown"], extensions=["extra"])
        body_html = insert_html_images(body_html, p["slug"])
        safe_title = html.escape(p["title"])
        post_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{safe_title} | Weekly AI Blog</title>
  <style>{PAGE_CSS}</style>
</head>
<body>
  <header><a href="../index.html">Weekly AI Blog</a></header>
  <article>
    <div class="date">{html.escape(p["date"])}</div>
    <h1>{safe_title}</h1>
    <img src="../{html.escape(p["cover_image"])}" alt="{safe_title}">
    {body_html}
  </article>
</body>
</html>"""
        (posts_out / f"{p['slug']}.html").write_text(post_html, encoding="utf-8")

    cards_html = ""
    for p in posts:
        safe_title = html.escape(p["title"])
        safe_summary = html.escape(p["summary"])
        cards_html += f"""
  <div class="card">
    <a href="posts/{html.escape(p['slug'])}.html">
      <img src="{html.escape(p['cover_image'])}" alt="{safe_title}">
    </a>
    <div class="card-body">
      <div class="date">{html.escape(p['date'])}</div>
      <h2><a href="posts/{html.escape(p['slug'])}.html">{safe_title}</a></h2>
      <p>{safe_summary}...</p>
    </div>
  </div>"""

    index_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Weekly AI Blog</title>
  <style>{PAGE_CSS}</style>
</head>
<body>
  <header><a href="index.html">Weekly AI Blog</a></header>
  <main>{cards_html or "<p>No posts published yet.</p>"}</main>
</body>
</html>"""
    (SITE_DIR / "index.html").write_text(index_html, encoding="utf-8")
    print(f"Done! Built site with {len(posts)} post(s). Open site/index.html to preview.")


if __name__ == "__main__":
    generate_new_post()
    build_site()