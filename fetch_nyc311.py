#!/usr/bin/env python3
"""Download a complete fixed-window NYC 311 extract with Socrata pagination."""

from __future__ import annotations

import csv
import io
import json
import ssl
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import certifi


BASE = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
START = "2026-01-01T00:00:00.000"
END = "2026-11-04T17:27:41.000"
PAGE_SIZE = 50_000
FIELDS = [
    "unique_key", "created_date", "closed_date", "agency", "agency_name",
    "complaint_type", "descriptor", "location_type", "incident_zip",
    "status", "due_date", "resolution_action_updated_date", "borough",
    "community_board", "council_district", "open_data_channel_type",
]
ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "data" / "raw" / "nyc311_2026_ytd_raw.csv"
META_PATH = ROOT / "data" / "raw" / "nyc311_2026_ytd_api_metadata.json"


def request_csv(params: dict[str, str], retries: int = 5) -> str:
    url = BASE + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "STAT5291-RQ1/1.0"})
    for attempt in range(retries):
        try:
            context = ssl.create_default_context(cafile=certifi.where())
            with urllib.request.urlopen(req, timeout=120, context=context) as response:
                return response.read().decode("utf-8-sig")
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def main() -> None:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    where = f"created_date >= '{START}' AND created_date < '{END}'"
    started = datetime.now(timezone.utc)
    page_log: list[dict[str, int]] = []
    total = 0

    count_text = request_csv({"$select": "count(*) as n", "$where": where})
    expected = int(list(csv.DictReader(io.StringIO(count_text)))[0]["n"])
    boundaries = [f"2026-{m:02d}-01T00:00:00.000" for m in range(1, 12)] + [END]
    tasks: list[tuple[str, str, int]] = []
    partition_counts: list[dict[str, int | str]] = []
    for p_start, p_end in zip(boundaries[:-1], boundaries[1:]):
        p_where = f"created_date >= '{p_start}' AND created_date < '{p_end}'"
        p_text = request_csv({"$select": "count(*) as n", "$where": p_where})
        p_count = int(list(csv.DictReader(io.StringIO(p_text)))[0]["n"])
        partition_counts.append({"start": p_start, "end": p_end, "rows": p_count})
        tasks.extend((p_start, p_end, offset) for offset in range(0, p_count, PAGE_SIZE))

    def fetch_page(task: tuple[str, str, int]) -> tuple[str, str, int, list[list[str]]]:
        p_start, p_end, offset = task
        p_where = f"created_date >= '{p_start}' AND created_date < '{p_end}'"
        params = {
            "$select": ",".join(FIELDS),
            "$where": p_where,
            "$order": "unique_key",
            "$limit": str(PAGE_SIZE),
            "$offset": str(offset),
        }
        text = request_csv(params)
        page_rows = list(csv.reader(io.StringIO(text)))
        return p_start, p_end, offset, page_rows[1:] if page_rows else []

    with RAW_PATH.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(FIELDS)
        with ThreadPoolExecutor(max_workers=4) as pool:
          for p_start, p_end, offset, data_rows in pool.map(fetch_page, tasks):
            writer.writerows(data_rows)
            n = len(data_rows)
            page_log.append({"partition_start": p_start, "partition_end": p_end, "offset": offset, "rows": n})
            total += n
            print(f"partition={p_start[:7]} offset={offset:,} rows={n:,} cumulative={total:,}", flush=True)

    partition_expected = sum(int(x["rows"]) for x in partition_counts)
    if total != partition_expected:
        raise RuntimeError(
            f"partition row-count mismatch: expected {partition_expected:,}, downloaded {total:,}"
        )

    finished = datetime.now(timezone.utc)
    metadata = {
        "dataset": "NYC 311 Service Requests from 2020 to Present",
        "dataset_identifier": "erm2-nwe9",
        "endpoint": BASE,
        "window_start_inclusive": START,
        "window_end_exclusive": END,
        "where_clause": where,
        "select_fields": FIELDS,
        "order_by": "unique_key",
        "page_size": PAGE_SIZE,
        "pages": page_log,
        "monthly_partition_counts": partition_counts,
        "rows_downloaded": total,
        "rows_expected_from_count_query": expected,
        "concurrent_workers": 4,
        "fetch_started_utc": started.isoformat(),
        "fetch_finished_utc": finished.isoformat(),
        "raw_file": RAW_PATH.name,
        "dynamic_source_note": (
            "The overall count query may change while NYC Open Data is being extracted. "
            "Completeness is validated against the sum of the saved monthly partition counts."
        ),
    }
    META_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {total:,} rows to {RAW_PATH}")


if __name__ == "__main__":
    main()