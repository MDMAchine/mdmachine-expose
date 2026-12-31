"""README funnel links and layout truth (v1.0 checklist item: README links).

Checks that README.md
  * links the site as a real Markdown link to https://mdmachine.audio,
  * gives the support address as a mailto: link to support@mdmachine.audio,
  * uses the same site URL the plugin About drawer opens (plugin/src/ExposeFrame.h kSiteUrl),
  * lists only Layout paths that exist on disk,
  * no longer claims the repo is at "slice 1" or that the plugins are only "planned".

Run with `pytest -s` to see the counts.
"""
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
README = os.path.join(ROOT, "README.md")
FRAME = os.path.join(ROOT, "plugin", "src", "ExposeFrame.h")

SITE = "https://mdmachine.audio"
SUPPORT = "support@mdmachine.audio"


def _readme():
    with open(README, encoding="utf-8") as f:
        return f.read()


def _md_links(text):
    return re.findall(r"\[([^\]]+)\]\(([^)\s]+)\)", text)


def test_site_link_present():
    links = _md_links(_readme())
    hits = [t for t, u in links if u.rstrip("/") == SITE]
    print(f"site links to {SITE}: {len(hits)} of {len(links)} links")
    assert len(hits) >= 1


def test_support_mailto_present():
    links = _md_links(_readme())
    hits = [t for t, u in links if u == "mailto:" + SUPPORT and SUPPORT in t]
    print(f"mailto links to {SUPPORT}: {len(hits)} of {len(links)} links")
    assert len(hits) >= 1


def test_site_url_matches_plugin_about_link():
    with open(FRAME, encoding="utf-8") as f:
        m = re.search(r'kSiteUrl\s*=\s*"([^"]+)"', f.read())
    assert m, "kSiteUrl not found in ExposeFrame.h"
    readme_sites = {u.rstrip("/") for _, u in _md_links(_readme()) if "mdmachine.audio" in u and u.startswith("http")}
    print(f"plugin kSiteUrl={m.group(1)} readme sites={sorted(readme_sites)}")
    assert readme_sites == {m.group(1).rstrip("/")}


def test_layout_paths_exist():
    text = _readme()
    sec = text.split("## Layout", 1)[1].split("\n## ", 1)[0]
    paths = re.findall(r"^\|\s*`([^`]+)`\s*\|", sec, flags=re.M)
    missing = [p for p in paths if not os.path.exists(os.path.join(ROOT, p))]
    print(f"layout paths: {len(paths)} listed, {len(missing)} missing {missing}")
    assert len(paths) >= 5
    assert missing == []


def test_status_not_stale():
    text = _readme()
    stale = [s for s in ("slice 1 (local only)", "AU, planned", "C++ sources (planned")
             if s in text]
    print(f"stale status phrases: {len(stale)} {stale}")
    assert stale == []
