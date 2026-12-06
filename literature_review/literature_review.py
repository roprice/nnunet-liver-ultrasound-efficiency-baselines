#!/usr/bin/env python3
"""
Literature search for liver mass detection and segmentation on ultrasound.

Searches PubMed, arXiv, Semantic Scholar, and medRxiv for prior work on
nnU-Net, training efficiency, and point-of-care ultrasound.

Saves a CSV checkpoint after each search or medRxiv page. Each timestamped
literature_review run directory contains per-source CSVs, combined_results.csv
(deduplicated by normalized title), and run_summary.json. The progress log is
saved next to the run directory. Share the exports and summary, not the checkpoint.

Usage:
    python3 literature_review.py
    python3 literature_review.py --source medrxiv --medrxiv-max-pages 3
    python3 literature_review.py --resume results/<run-directory>

APIs used:
    - PubMed E-utilities (NCBI)
    - arXiv API (up to 200 records per query, as with PubMed)
    - Semantic Scholar relevance search (up to 100 per query; reads the optional
      SEMANTIC_SCHOLAR_API_KEY environment variable)
    - medRxiv date-range metadata API (matches titles and abstracts locally)

The script pauses between requests. A full medRxiv scan can take a long time;
use --medrxiv-start and --medrxiv-end to narrow its date range.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def keyword_query(label, description, groups, semantic_queries):
    """Share AND-of-OR keyword groups across the three Boolean-style searches."""
    pubmed = " AND ".join(
        "(" + " OR ".join(f'"{term}"[All Fields]' for term in group) + ")"
        for group in groups
    )
    arxiv = " AND ".join(
        "(" + " OR ".join(f'all:"{term}"' for term in group) + ")"
        for group in groups
    )
    return {
        "label": label, "description": description, "pubmed": pubmed,
        "arxiv": arxiv, "semantic_scholar": semantic_queries, "medrxiv": groups,
    }


LIVER = ("liver", "hepatic")
ULTRASOUND = ("ultrasound", "ultrasonography", "B-mode")
DETECTION = ("detection", "localization", "YOLO", "object detection")
LESION = ("mass", "tumor", "tumour", "lesion")
METHOD = ("deep learning", "neural network", "DL", "machine learning", "ML",
          "artificial intelligence", "AI")
DATA_EFFICIENCY = ("data efficiency", "learning curve", "sample efficiency")
COMPUTE_EFFICIENCY = ("compute efficiency", "computational efficiency", "compute budget",
                      "training cost", "training time", "GPU hours", "energy efficiency",
                      "energy use", "energy consumption", "power consumption",
                      "carbon footprint", "carbon emissions", "CO2 emissions")


QUERIES = [
    {
        "label": "nnunet_liver_ultrasound",
        "description": "nnU-Net AND liver AND ultrasound",
        "pubmed": '("nnU-Net"[All Fields] OR "nnUNet"[All Fields]) AND ("liver"[All Fields] OR "hepatic"[All Fields]) AND ("ultrasound"[All Fields] OR "ultrasonography"[All Fields] OR "B-mode"[All Fields])',
        "arxiv": '(all:"nnU-Net" OR all:"nnUNet") AND (all:liver OR all:hepatic) AND (all:ultrasound OR all:ultrasonography OR all:"B-mode")',
        "semantic_scholar": ("nnU-Net liver ultrasound segmentation",),
        "medrxiv": (("nnU-Net", "nnUNet"), ("liver", "hepatic"),
                    ("ultrasound", "ultrasonography", "B-mode")),
    },
    {
        "label": "nnunet_liver_ultrasound_broad",
        "description": "nnU-Net AND liver ultrasound (broader)",
        "pubmed": '("nnU-Net"[All Fields] OR "nnUNet"[All Fields]) AND "liver ultrasound"[All Fields]',
        "arxiv": '(all:"nnU-Net" OR all:"nnUNet") AND all:"liver ultrasound"',
        "semantic_scholar": ("nnUNet liver ultrasound",),
        "medrxiv": (("nnU-Net", "nnUNet"), ("liver ultrasound",)),
    },
    {
        "label": "data_efficiency_liver_ultrasound",
        "description": "data efficiency AND liver AND ultrasound segmentation",
        "pubmed": '("data efficiency"[All Fields] OR "learning curve"[All Fields] OR "sample efficiency"[All Fields]) AND ("liver"[All Fields]) AND ("ultrasound"[All Fields]) AND ("segmentation"[All Fields])',
        "arxiv": '(all:"data efficiency" OR all:"learning curve" OR all:"sample efficiency") AND all:liver AND all:ultrasound AND all:segmentation',
        "semantic_scholar": ("data efficiency liver ultrasound segmentation",),
        "medrxiv": (("data efficiency", "learning curve", "sample efficiency"),
                    ("liver",), ("ultrasound",), ("segmentation",)),
    },
    keyword_query(
        "liver_ultrasound_detection_dl", "AI for liver mass detection on ultrasound",
        (LIVER, ULTRASOUND, DETECTION, LESION, METHOD),
        tuple(f"liver ultrasound lesion detection {term}" for term in ("deep learning", "YOLO", "focal liver lesion")),
    ),
    keyword_query(
        "nnunet_2d_liver_ultrasound", "2D nnU-Net for liver ultrasound detection",
        (("nnU-Net", "nnUNet", "nn-Net"), ("2D", "two-dimensional"), LIVER, ULTRASOUND,
         DETECTION),
        ("2D nnUNet liver ultrasound detection", "2D nn Net liver ultrasound detection"),
    ),
    keyword_query(
        "compute_efficiency_liver_ultrasound", "Compute, energy, and carbon in liver ultrasound detection",
        (("liver",), ("ultrasound",), DETECTION, COMPUTE_EFFICIENCY),
        tuple(f"liver ultrasound detection {term}" for term in
              ("computational efficiency training cost", "energy consumption", "carbon footprint")),
    ),
    keyword_query(
        "pocus_handheld_ultrasound", "Point-of-care and handheld ultrasound (general)",
        (("POCUS", "point-of-care ultrasound", "handheld ultrasound", "hand-held ultrasound",
          "portable ultrasound", "pocket ultrasound"),),
        ("POCUS point of care ultrasound", "handheld portable ultrasound"),
    ),
    keyword_query(
        "training_efficiency_liver_mass_gap", "Gap check: training efficiency in liver mass detection",
        (LIVER, ULTRASOUND, DETECTION, LESION, METHOD + ("nnU-Net", "nnUNet"),
         DATA_EFFICIENCY + COMPUTE_EFFICIENCY + ("training efficiency", "training budget",
                                                 "training set size", "small training set")),
        tuple(f"liver mass ultrasound detection {term}" for term in
              ("training efficiency", "training set size learning curve", "training cost compute budget",
               "training energy consumption carbon footprint")),
    ),
]

USER_AGENT = "NoveltySearch/1.0 (academic literature search; contact: github.com/roprice/liver-us-nnunet-baselines)"
SOURCE_NAMES = {"pubmed": "PubMed", "arxiv": "Arxiv", "semantic_scholar": "Semantic Scholar", "medrxiv": "medRxiv"}
FIELDS = ["source", "query_label", "title", "authors", "year", "journal", "doi", "url", "abstract"]
RESULT_LIMITS = {"pubmed": 200, "arxiv": 200, "semantic_scholar": 100}
SEARCH_ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError, ET.ParseError)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get(url: str, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def normalize_title(title: str) -> str:
    """Lowercase, remove characters other than ASCII letters, digits, and whitespace, then collapse whitespace."""
    t = title.lower()
    t = re.sub(r"[^a-z0-9\s]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def title_hash(title: str) -> str:
    return hashlib.md5(normalize_title(title).encode()).hexdigest()


# ---------------------------------------------------------------------------
# PubMed
# ---------------------------------------------------------------------------

def search_pubmed(query: str, label: str) -> list[dict]:
    """Search PubMed via E-utilities and fetch article metadata."""
    print(f"  PubMed: searching '{label}'...")

    # Step 1: esearch to get PMIDs
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    search_url = (
        f"{base}esearch.fcgi?db=pubmed&retmode=json&retmax={RESULT_LIMITS['pubmed']}"
        f"&term={urllib.parse.quote(query)}"
    )
    result = json.loads(_get(search_url))["esearchresult"]
    id_list = result["idlist"]
    count = int(result["count"])
    print(f"    Found {count} results, fetching {len(id_list)} records")

    if not id_list:
        if count:
            raise ValueError("PubMed reported hits but supplied no IDs")
        return []

    time.sleep(0.5)  # rate limit

    # Step 2: efetch to get metadata
    ids = ",".join(id_list)
    fetch_url = f"{base}efetch.fcgi?db=pubmed&retmode=xml&id={ids}"
    records = []
    root = ET.fromstring(_get(fetch_url))
    for article in root.findall(".//PubmedArticle"):
        title_el = article.find(".//ArticleTitle")
        abstract_els = article.findall(".//AbstractText")
        pmid_el = article.find(".//PMID")
        year_el = article.find(".//PubDate/Year")
        journal_el = article.find(".//Journal/Title")

        # Authors
        authors = []
        for author in article.findall(".//Author"):
            last = author.findtext("LastName", "")
            fore = author.findtext("ForeName", "")
            if last:
                authors.append(f"{last}, {fore}".strip(", "))

        doi = article.findtext("./PubmedData/ArticleIdList/ArticleId[@IdType='doi']", "").strip()

        title = title_el.text if title_el is not None else ""
        records.append({
            "source": "PubMed",
            "query_label": label,
            "title": title,
            "authors": "; ".join(authors[:5]) + (" et al." if len(authors) > 5 else ""),
            "year": year_el.text if year_el is not None else "",
            "abstract": " ".join(
                (el.get("Label", "") + ": " if el.get("Label") else "") + (el.text or "")
                for el in abstract_els
            ) if abstract_els else "",
            "doi": doi,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid_el.text}/" if pmid_el is not None else "",
            "journal": journal_el.text if journal_el is not None else "",
        })

    if len(records) != len(id_list):
        raise ValueError(f"PubMed returned {len(records)} articles for {len(id_list)} requested IDs")
    return records


# ---------------------------------------------------------------------------
# Arxiv
# ---------------------------------------------------------------------------

def search_arxiv(query: str, label: str) -> list[dict]:
    """Search the arXiv API."""
    print(f"  Arxiv: searching '{label}'...")
    url = (
        f"https://export.arxiv.org/api/query?"
        f"search_query={urllib.parse.quote(query)}&start=0&max_results={RESULT_LIMITS['arxiv']}"
    )
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(_get(url))
    entries = root.findall("atom:entry", ns)
    if root.find("{http://a9.com/-/spec/opensearch/1.1/}totalResults") is None or any(
        "/api/errors" in entry.findtext("atom:id", "", ns) for entry in entries
    ):
        raise ValueError("arXiv did not return a valid search feed")
    print(f"    Found {len(entries)} results")

    records = []
    for entry in entries:
        title = entry.findtext("atom:title", "", ns).replace("\n", " ").strip()
        summary = entry.findtext("atom:summary", "", ns).replace("\n", " ").strip()
        published = entry.findtext("atom:published", "", ns)[:4]
        link = entry.findtext("atom:id", "", ns)

        authors = []
        for author in entry.findall("atom:author", ns):
            name = author.findtext("atom:name", "", ns)
            if name:
                authors.append(name)

        # Try to find DOI in links
        doi = ""
        for link_el in entry.findall("atom:link", ns):
            href = link_el.get("href", "")
            if "doi.org" in href:
                doi = href.replace("https://doi.org/", "").replace("http://doi.org/", "")

        records.append({
            "source": "Arxiv",
            "query_label": label,
            "title": title,
            "authors": "; ".join(authors[:5]) + (" et al." if len(authors) > 5 else ""),
            "year": published,
            "abstract": summary[:1000],
            "doi": doi,
            "url": link,
            "journal": "arXiv preprint",
        })

    return records


# ---------------------------------------------------------------------------
# Semantic Scholar
# ---------------------------------------------------------------------------

def retry_delay(header: str | None, fallback: int) -> float:
    if header:
        try:
            return max(1, int(header))
        except ValueError:
            try:
                return max(1, (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds())
            except (ValueError, TypeError, OverflowError):
                pass
    return fallback


def search_semantic_scholar(query: str, label: str, attempts: int = 3) -> list[dict]:
    """Search by relevance and retry temporary HTTP errors."""
    print(f"  Semantic Scholar: searching '{label}'...")
    fields = "title,authors,year,abstract,externalIds,venue"
    url = (
        f"https://api.semanticscholar.org/graph/v1/paper/search"
        f"?query={urllib.parse.quote(query)}&limit={RESULT_LIMITS['semantic_scholar']}&fields={fields}"
    )
    key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    headers = {"x-api-key": key} if key else None
    for attempt in range(1, attempts + 1):
        try:
            result = json.loads(_get(url, headers))
            break
        except urllib.error.HTTPError as exc:
            if attempt == attempts or (exc.code != 429 and not 500 <= exc.code < 600):
                raise
            delay = retry_delay(exc.headers.get("Retry-After"), 5 * attempt)
            print(f"    HTTP {exc.code}; retrying after {delay:g}s")
            time.sleep(delay)

    total = result["total"]
    papers = result.get("data", []) if total == 0 else result["data"]
    print(f"    Found {total} total, fetched {len(papers)} records")

    records = []
    for paper in papers:
        authors = paper.get("authors", [])
        author_names = [a.get("name", "") for a in authors[:5]]
        if len(authors) > 5:
            author_names.append("et al.")

        ext_ids = paper.get("externalIds", {}) or {}
        doi = ext_ids.get("DOI", "")
        arxiv_id = ext_ids.get("ArXiv", "")

        url_str = ""
        if doi:
            url_str = f"https://doi.org/{doi}"
        elif arxiv_id:
            url_str = f"https://arxiv.org/abs/{arxiv_id}"

        records.append({
            "source": "Semantic Scholar",
            "query_label": label,
            "title": paper.get("title", ""),
            "authors": "; ".join(author_names),
            "year": str(paper.get("year", "")),
            "abstract": (paper.get("abstract", "") or "")[:1000],
            "doi": doi,
            "url": url_str,
            "journal": paper.get("venue", "") or "",
        })

    return records


# ---------------------------------------------------------------------------
# medRxiv
# ---------------------------------------------------------------------------

def medrxiv_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def medrxiv_patterns(queries):
    return {
        label: [
            re.compile(r"\b(?:" + "|".join(re.escape(medrxiv_text(term)) for term in group)
                       + r")s?\b")
            for group in groups
        ]
        for label, groups in queries.items()
    }


def medrxiv_page(settings, cursor, patterns):
    url = f"https://api.biorxiv.org/details/medrxiv/{settings['start']}/{settings['end']}/{cursor}"
    if settings["category"]:
        url += "?" + urllib.parse.urlencode({"category": settings["category"]})
    result = json.loads(_get(url))
    message = result["messages"][0]
    if message["status"].lower() == "no posts found" and cursor == 0:
        return [], 0, 0
    if message["status"] != "ok":
        raise ValueError(message["status"])
    papers = result["collection"]
    total = int(message["total"])
    next_cursor = cursor + len(papers)
    if int(message["cursor"]) != cursor or next_cursor > total or (not papers and cursor < total):
        raise ValueError("unexpected medRxiv pagination response")

    records = []
    for paper in papers:
        title = paper["title"] or ""
        abstract = paper["abstract"] or ""
        text = medrxiv_text(title) + "\n" + medrxiv_text(abstract)
        for label, groups in patterns.items():
            if all(group.search(text) for group in groups):
                records.append({
                    "source": "medRxiv",
                    "query_label": label,
                    "title": title,
                    "authors": paper["authors"],
                    "year": paper["date"][:4],
                    "abstract": abstract,
                    "doi": paper["doi"],
                    "url": f"https://doi.org/{paper['doi']}",
                    "journal": "medRxiv preprint",
                })
    return records, next_cursor, total


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def deduplicate(records: list[dict]) -> list[dict]:
    """Deduplicate by exact normalized-title hash, keeping the first occurrence."""
    seen = set()
    unique = []
    for r in records:
        h = title_hash(r["title"])
        if h not in seen:
            seen.add(h)
            unique.append(r)
    return unique


# ---------------------------------------------------------------------------
# CSV checkpoint and exports
# ---------------------------------------------------------------------------

@contextmanager
def atomic_output(path):
    temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                       dir=path.parent, prefix=f".{path.name}.", delete=False)
    try:
        with temp:
            yield temp
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def save_checkpoint(directory, state, records):
    # One replacement commits the fetched rows and the next cursor together.
    with atomic_output(directory / "checkpoint.csv") as file:
        writer = csv.DictWriter(file, fieldnames=["state_json", *FIELDS])
        writer.writeheader()
        writer.writerow({"state_json": json.dumps(state)})
        writer.writerows(records)


def load_checkpoint(directory):
    with (directory / "checkpoint.csv").open(newline="", encoding="utf-8") as file:
        rows = csv.DictReader(file)
        state = json.loads(next(rows)["state_json"])
        if state.get("version") != 1:
            raise ValueError("unsupported checkpoint version")
        records = [{field: row[field] for field in FIELDS} for row in rows]
    return state, records


def write_results(path, records):
    with atomic_output(path) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)


def export_results(directory, state, records, changed_sources):
    for source in changed_sources:
        write_results(directory / f"{source}.csv",
                      (row for row in records if row["source"] == SOURCE_NAMES[source]))

    unique = deduplicate(records)
    if changed_sources:
        def sort_key(row):
            year = row["year"] or ""
            return (-(int(year) if year.isdigit() else 0), row["title"])

        write_results(directory / "combined_results.csv", sorted(unique, key=sort_key))

    summary = {**state, "combined_unique_rows": len(unique), "sources": {}}
    for source in state["selected_sources"]:
        jobs = [job for job in state["jobs"] if job["source"] == source]
        statuses = {job["status"] for job in jobs}
        status = next(iter(statuses)) if len(statuses) == 1 else "partial"
        counts = Counter(row["query_label"] for row in records if row["source"] == SOURCE_NAMES[source])
        summary["sources"][source] = {
            "status": status, "rows": sum(counts.values()), "rows_by_query": dict(counts),
        }
    with atomic_output(directory / "run_summary.json") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")


def store_progress(directory, state, records, job, new_rows, **updates):
    job.update(updates)
    job["rows"] += len(new_rows)
    records.extend(new_rows)
    save_checkpoint(directory, state, records)
    export_results(directory, state, records, [job["source"]] if new_rows else [])


def failure_details(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return {"message": str(exc), "http_status": exc.code,
                "retry_after": exc.headers.get("Retry-After")}
    return {"message": str(exc)}


def run_medrxiv(directory, state, records, job, page_limit):
    settings = state["medrxiv"]
    patterns = medrxiv_patterns(job["queries"])
    print(f"  medRxiv: {settings['start']} to {settings['end']}, starting at cursor {job['next_cursor']}")
    pages = 0
    while True:
        try:
            rows, cursor, total = medrxiv_page(settings, job["next_cursor"], patterns)
        except SEARCH_ERRORS as exc:
            print(f"    WARNING: medRxiv failed at cursor {job['next_cursor']}: {exc}")
            store_progress(directory, state, records, job, [], status="failed", error=failure_details(exc))
            return

        pages += 1
        finished = cursor == total
        capped = page_limit is not None and pages == page_limit
        store_progress(directory, state, records, job, rows, next_cursor=cursor, total_metadata=total,
                       status="complete" if finished else "partial", error=None,
                       stop_reason="page limit reached" if capped and not finished else None)
        if pages == 1 or finished or capped or cursor % 3000 == 0:
            print(f"    Saved medRxiv checkpoint: {cursor}/{total} metadata records, {job['rows']} matches")
        if finished or capped:
            return
        time.sleep(1)


def run_searches(directory, state, records, args):
    searches = {"pubmed": search_pubmed, "arxiv": search_arxiv,
                "semantic_scholar": search_semantic_scholar}
    delays = {"pubmed": 0.5, "arxiv": 3, "semantic_scholar": 1}
    previous_source = None
    for job in state["jobs"]:
        if job["status"] == "complete":
            continue
        source = job["source"]
        if source == "medrxiv":
            run_medrxiv(directory, state, records, job, args.medrxiv_max_pages)
            continue

        if source == previous_source:
            time.sleep(delays[source])
        previous_source = source
        kwargs = {}
        if source == "semantic_scholar":
            kwargs["attempts"] = args.semantic_scholar_attempts
        try:
            rows = searches[source](job["query"], job["label"], **kwargs)
        except SEARCH_ERRORS as exc:
            print(f"    WARNING: {SOURCE_NAMES[source]} search failed: {exc}")
            store_progress(directory, state, records, job, [], status="failed", error=failure_details(exc))
        else:
            store_progress(directory, state, records, job, rows, status="complete", error=None)


def initial_state(args, now):
    sources = [source for source in SOURCE_NAMES if not args.source or source in args.source]
    queries = [q for q in QUERIES if args.query is None or q["label"] == args.query]
    jobs = []
    for source in sources:
        if source == "medrxiv":
            jobs.append({"source": source, "status": "not_started", "rows": 0, "next_cursor": 0,
                         "queries": {q["label"]: q[source] for q in queries}})
            continue
        for q in queries:
            terms = q[source] if source == "semantic_scholar" else [q[source]]
            for index, term in enumerate(terms, 1):
                if source == "semantic_scholar" and args.semantic_scholar_variant not in (None, index):
                    continue
                jobs.append({"source": source, "status": "not_started", "rows": 0,
                             "label": q["label"], "query": term, "result_limit": RESULT_LIMITS[source]})
    return {
        "version": 1, "started_at_utc": now.isoformat(), "selected_sources": sources,
        "medrxiv": {"start": str(args.medrxiv_start or date(2019, 6, 1)),
                    "end": str(args.medrxiv_end or now.date()), "category": args.medrxiv_category},
        "jobs": jobs,
    }


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


class LoggedStream:
    def __init__(self, stream, log):
        self.stream = stream
        self.log = log

    def write(self, text):
        self.log.write(text)
        return self.stream.write(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Search for prior work on liver ultrasound detection, segmentation, and efficiency")
    parser.add_argument("--output", type=Path, help="Parent for new run directories (default: results/ beside this script)")
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR", help="Continue an existing run using its checkpoint.csv")
    parser.add_argument("--source", action="append", choices=SOURCE_NAMES, help="Select a source; repeat to select several")
    parser.add_argument("--query", choices=[q["label"] for q in QUERIES], help="Run only this query label")
    parser.add_argument("--semantic-scholar-variant", type=positive_int, help="Select one variant (1-based); requires --query")
    parser.add_argument("--semantic-scholar-attempts", type=positive_int, default=3, help="Maximum attempts per request (default: 3)")
    parser.add_argument("--medrxiv-start", type=date.fromisoformat, help="First posting date (default: 2019-06-01)")
    parser.add_argument("--medrxiv-end", type=date.fromisoformat, help="Last posting date (default: today UTC)")
    parser.add_argument("--medrxiv-category", help="Limit medRxiv to one subject category (default: all)")
    parser.add_argument("--medrxiv-max-pages", type=positive_int, help="Maximum pages this invocation (also works with --resume)")
    args = parser.parse_args(argv)
    if args.resume:
        if any((args.output, args.source, args.query, args.semantic_scholar_variant,
                args.medrxiv_start, args.medrxiv_end, args.medrxiv_category)):
            parser.error("--resume uses the original sources, queries and date range; only request/page limits can change")
        directory = args.resume
        try:
            state, records = load_checkpoint(directory)
        except (OSError, KeyError, ValueError, StopIteration, csv.Error) as exc:
            parser.error(f"could not read {directory / 'checkpoint.csv'}: {exc}")
    else:
        if args.semantic_scholar_variant is not None:
            query = next((q for q in QUERIES if q["label"] == args.query), None)
            if query is None or args.semantic_scholar_variant > len(query["semantic_scholar"]):
                parser.error("--semantic-scholar-variant requires a --query with that variant")
        now = datetime.now(timezone.utc)
        state = initial_state(args, now)
        if state["medrxiv"]["start"] > state["medrxiv"]["end"]:
            parser.error("--medrxiv-start must be on or before --medrxiv-end")
        parent = args.output or Path(__file__).resolve().parent / "results"
        directory = parent / now.strftime("literature_review_%Y%m%d_%H%M%S_%f_UTC")
        directory.mkdir(parents=True, exist_ok=False)
        records = []
        save_checkpoint(directory, state, records)

    started_at = datetime.fromisoformat(state["started_at_utc"])
    log_path = directory.parent / started_at.strftime("literature_review_%Y%m%d_%H%M%S_UTC.log")
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(LoggedStream(sys.stdout, log)), redirect_stderr(LoggedStream(sys.stderr, log)):
            print(f"Results directory: {directory.resolve()}", flush=True)
            print(f"Progress log: {log_path.resolve()}")
            try:
                export_results(directory, state, records, state["selected_sources"])
                run_searches(directory, state, records, args)
            except KeyboardInterrupt:
                print(f"\nInterrupted. Resume from saved progress with --resume {str(directory.resolve())!r}")
                return 130
            except Exception:
                traceback.print_exc(file=log)
                raise
            print(f"Saved results and run_summary.json in {directory.resolve()}")
    return int(any(job["status"] == "failed" for job in state["jobs"]))


if __name__ == "__main__":
    raise SystemExit(main())
