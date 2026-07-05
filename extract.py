#!/usr/bin/env python3
"""Extract product line items and price escalators from contract PDFs (digital or scanned)
using Azure OpenAI, keeping the text-based and image-based extraction passes independent.

Usage:
    python3 extract.py path/to/contract.pdf          # writes to Postgres (DB_* env vars) + terminal
    python3 extract.py path/to/pdf_folder/ -o out.csv  # also writes a file
    python3 extract.py path/to/contract.pdf --no-db    # skip the database

Pipeline stages are kept as separate functions (even though they all live in this one file) so
any one of them can later be promoted to its own agent - e.g. a reconciliation agent that
resolves conflicts when the text pass and image pass disagree on the same page, or a review
agent that re-checks low-confidence line items against the source before they're written out:

  1. classify_and_render        - split a PDF into text pages and image-only (scanned) pages
  2. preprocess_for_vision      - clean up scanned pages before they hit the vision model
  3. extract_from_text/_images  - independent LLM passes, one per modality
  4. standardize_line_item/_escalator - deterministic field derivation (no LLM math)
  5. print + write results
"""
import argparse
import base64
import csv
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
import psycopg2
from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, AzureOpenAI
from pydantic import BaseModel, Field
from PIL import Image, ImageFilter, ImageOps

# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------

TEXT_DENSITY_THRESHOLD = 40  # chars; below this a page is treated as image-only
IMAGE_AREA_THRESHOLD = 0.10  # fraction of page area covered by embedded images; above this,
                              # the page likely holds a pricing table rendered as a graphic
                              # (common when a doc is exported from a design tool), so it's
                              # routed through the vision pass instead of the text pass
RENDER_ZOOM = 3.0  # ~3x zoom on a 72dpi base page is roughly 216dpi, plenty for OCR-grade legibility
MAX_TEXT_CHARS = 100_000  # keep well within the model's context window
IMAGE_CHUNK_SIZE = 6  # max pages sent as images in a single vision call
LOW_CONFIDENCE_THRESHOLD = 0.6

LINE_ITEM_FIELDS = ["product_id", "product_name", "region", "quantity", "unit_cost",
                     "discount", "total_cost", "confidence", "reference", "derived_fields"]
ESCALATOR_FIELDS = ["product_id", "value", "unit", "mechanism", "region", "confidence", "reference"]

# --------------------------------------------------------------------------------------
# Schema for what the LLM reports (raw values, nulls where not stated - no LLM math here;
# missing fields are derived deterministically later in standardize_line_item)
# --------------------------------------------------------------------------------------


class RawLineItem(BaseModel):
    product_id: Optional[str] = None
    product_name: str
    region: Optional[str] = None
    quantity: Optional[float] = None
    unit_cost: Optional[float] = None
    discount: Optional[float] = None  # fraction, e.g. 0.10 for 10%
    total_cost_before_discount: Optional[float] = None
    total_cost_after_discount: Optional[float] = None
    confidence: float = Field(ge=0, le=1)
    reference: str


class RawEscalator(BaseModel):
    product_id: Optional[str] = None  # set when the escalator is specific to one product/SKU line
                                       # rather than a single contract-wide rate; without this,
                                       # two different products that happen to share the same
                                       # rate+region are indistinguishable and get collapsed
    value: Optional[float] = None
    unit: Optional[str] = None  # "percent" | "currency"
    mechanism: Optional[str] = None  # "flat_percentage" | "fixed_amount" | "index_linked"
    region: Optional[str] = None
    confidence: float = Field(ge=0, le=1)
    reference: str


class RawExtraction(BaseModel):
    line_items: list[RawLineItem] = []
    escalators: list[RawEscalator] = []


SCHEMA_JSON = RawExtraction.model_json_schema()

SYSTEM_PROMPT = f"""You are extracting structured pricing data from an enterprise software contract.

Extract two kinds of things:

1. line_items: one entry per distinct product/SKU line, per region if the same product is priced
   separately by region (e.g. Americas, EMEA, APJC). Do not merge regions together - if a product
   has three regional rows, return three line items.
2. escalators: any price escalation / uplift clause. Set product_id when the escalator is specific
   to one product/SKU line (e.g. a per-line rate in a schedule table) - leave product_id null only
   for a single rate that genuinely applies contract-wide. Never assume two escalators are the same
   record just because they share a value and region - if the source lists a rate per product line,
   emit one escalator per product line even when the rates happen to match. Classify each by
   mechanism:
   - "flat_percentage": a fixed percentage increase each renewal (e.g. "5% increase annually").
     Report that percentage as value.
   - "fixed_amount": a fixed currency uplift each renewal. Report that amount as value.
   - "index_linked": increase tied to an index (e.g. CPI), often phrased as "the greater of
     [index change] or [floor]%". These still state a concrete floor/minimum number even though
     the final applied value depends on the index at renewal time - report that stated floor
     number as value (do not leave value null just because the full amount is conditional; the
     floor is a real number written in the contract).

   Do NOT emit an escalator record for prose that merely cross-references or points to a schedule
   for the actual figures (e.g. "the escalator differs by region, as set out in Schedule 2") -
   that is a pointer, not data. Only extract from the place that actually states a rate or amount.
   If a clause has nothing concrete to report, skip it rather than emitting a record with a null
   value.

3. line_items must carry actual pricing: only emit a line item when at least one of quantity,
   unit_cost, discount, or total cost is stated for it. A bare mention of a product/region with no
   pricing (e.g. a deployment-scope or "available in APJC" note) is not a line item - skip it.

Only report values that are actually stated in the source for that line - use null for anything
not stated. Do NOT calculate or infer missing numbers yourself (e.g. do not derive unit cost from
a total) - that is done separately downstream.

For every line item and escalator also return:
- confidence: your own 0-1 confidence that you read this specific value correctly from the source.
- reference: a short quote or clear pointer (section number, exhibit/table name, row) showing
  exactly where in the page you found it.

Return JSON matching this schema exactly:
{json.dumps(SCHEMA_JSON, indent=2)}

Rules:
- discount is a fraction (10% -> 0.10), not a percent integer.
- unit (for escalators) is "percent" or "currency".
- Never fabricate a value. If it is not written on the page, leave it null.
- Return JSON only, no commentary.
"""

# --------------------------------------------------------------------------------------
# 1. PDF page classification - split into digital-text pages vs. scanned/image pages
# --------------------------------------------------------------------------------------


def classify_and_render(pdf_path: Path, render_zoom: float = RENDER_ZOOM):
    """Returns (text_pages, image_pages): text_pages is [(page_number, text), ...],
    image_pages is [(page_number, fitz.Pixmap), ...] for pages with no real text layer."""
    doc = fitz.open(pdf_path)
    text_pages, image_pages = [], []
    try:
        for i, page in enumerate(doc):
            page_number = i + 1
            text = page.get_text().strip()

            if _embedded_image_area_fraction(page) >= IMAGE_AREA_THRESHOLD:
                # A pricing table (or other key content) is likely embedded as a graphic here.
                # Render the whole page so the vision pass sees the table plus any surrounding
                # text/captions together - the text-only pass would otherwise miss the table
                # entirely and only pick up incidental prose from the same page.
                pixmap = page.get_pixmap(matrix=fitz.Matrix(render_zoom, render_zoom))
                image_pages.append((page_number, pixmap))
            elif len(text) >= TEXT_DENSITY_THRESHOLD:
                text_pages.append((page_number, text))
            else:
                pixmap = page.get_pixmap(matrix=fitz.Matrix(render_zoom, render_zoom))
                image_pages.append((page_number, pixmap))
    finally:
        doc.close()
    return text_pages, image_pages


def _embedded_image_area_fraction(page: "fitz.Page") -> float:
    page_area = page.rect.width * page.rect.height
    if page_area == 0:
        return 0.0
    image_area = sum(
        (b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1])
        for b in page.get_text("dict")["blocks"]
        if b.get("type") == 1
    )
    return image_area / page_area


# --------------------------------------------------------------------------------------
# 2. Image preprocessing for scanned pages
# --------------------------------------------------------------------------------------


def preprocess_for_vision(pixmap: "fitz.Pixmap") -> str:
    """Grayscale + contrast stretch + light sharpening, returned as a base64 PNG.

    This is a cheap pass that reliably helps low-clarity scans (faded print, uneven lighting,
    low-contrast photocopies) without the harsh information loss of a hard black/white threshold,
    which can clip thin table borders and small digits.
    """
    image = Image.open(io.BytesIO(pixmap.tobytes("png")))
    grayscale = ImageOps.grayscale(image)
    contrasted = ImageOps.autocontrast(grayscale, cutoff=1)
    sharpened = contrasted.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))

    buf = io.BytesIO()
    sharpened.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------------------
# 3. LLM passes - text and image are always sent in separate calls, never mixed
# --------------------------------------------------------------------------------------


CALL_TIMEOUT_SECONDS = 180.0  # multi-image vision calls can legitimately take a minute+
CALL_MAX_ATTEMPTS = 4  # on top of the SDK's own built-in retries, for when a long vision
                        # request drops mid-flight (observed in practice on flaky networks)
CALL_RETRY_BACKOFF_SECONDS = 5.0


def build_client() -> tuple[AzureOpenAI, str]:
    load_dotenv()
    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
    api_key = os.environ["AZURE_OPENAI_API_KEY"]
    api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
    deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
    client = AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
        timeout=CALL_TIMEOUT_SECONDS,
        max_retries=2,
    )
    return client, deployment


def _call(client: AzureOpenAI, deployment: str, user_content, label: str) -> RawExtraction:
    last_error: Exception | None = None
    for attempt in range(1, CALL_MAX_ATTEMPTS + 1):
        try:
            response = client.chat.completions.create(
                model=deployment,
                response_format={"type": "json_object"},
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
            )
            raw = response.choices[0].message.content
            try:
                return RawExtraction.model_validate(json.loads(raw))
            except Exception as e:
                raise ValueError(f"model returned invalid JSON for {label}: {e}") from e
        except (APIConnectionError, APITimeoutError) as e:
            last_error = e
            if attempt < CALL_MAX_ATTEMPTS:
                wait = CALL_RETRY_BACKOFF_SECONDS * attempt
                print(f"  {label}: connection error on attempt {attempt}/{CALL_MAX_ATTEMPTS}, "
                      f"retrying in {wait:.0f}s...", file=sys.stderr)
                time.sleep(wait)
    raise last_error


def _tag_references(result: RawExtraction, tag: str) -> RawExtraction:
    for item in result.line_items:
        item.reference = f"[{tag}] {item.reference}"
    for esc in result.escalators:
        esc.reference = f"[{tag}] {esc.reference}"
    return result


def extract_from_text(client: AzureOpenAI, deployment: str, text_pages: list) -> RawExtraction:
    """One call covering every digital-text page of the document."""
    if not text_pages:
        return RawExtraction()

    content = "\n\n".join(f"[Page {n}]\n{t}" for n, t in text_pages)
    if len(content) > MAX_TEXT_CHARS:
        print(f"  warning: text pass truncated to {MAX_TEXT_CHARS} chars", file=sys.stderr)
        content = content[:MAX_TEXT_CHARS]

    result = _call(client, deployment, content, "text pass")
    return _tag_references(result, "text")


def extract_from_images(client: AzureOpenAI, deployment: str, image_pages_b64: list) -> RawExtraction:
    """One or more calls covering every scanned/image page, chunked to keep vision payloads small."""
    merged = RawExtraction()
    for start in range(0, len(image_pages_b64), IMAGE_CHUNK_SIZE):
        chunk = image_pages_b64[start : start + IMAGE_CHUNK_SIZE]
        content = [{"type": "text", "text": "Read the following scanned page(s) carefully, including any tables."}]
        for page_number, image_b64 in chunk:
            content.append({"type": "text", "text": f"[Page {page_number}]"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}})

        result = _call(client, deployment, content, f"image pass (pages {chunk[0][0]}-{chunk[-1][0]})")
        _tag_references(result, "image")
        merged.line_items.extend(result.line_items)
        merged.escalators.extend(result.escalators)
    return merged


# --------------------------------------------------------------------------------------
# 4. Standardization - deterministic derivation of missing fields (no LLM math)
# --------------------------------------------------------------------------------------


CONSISTENCY_TOLERANCE = 0.0001  # relative difference above which a stated unit_cost/total_cost
                                 # disagreement is treated as a probable transcription error.
                                 # Contract math is normally exact, so even small deviations
                                 # (e.g. a transposed digit like $79,002 -> $79,020, a ~0.023%
                                 # difference) are worth flagging rather than silently trusting
                                 # the model's self-rated confidence.


def standardize_line_item(item: RawLineItem) -> dict:
    unit_cost = item.unit_cost
    total_after = item.total_cost_after_discount
    discount = item.discount or 0.0
    quantity = item.quantity
    confidence = item.confidence
    derived: list[str] = []

    stated_unit_cost = unit_cost
    stated_total_after = total_after

    if unit_cost is None and quantity:
        if total_after is not None and discount < 1:
            total_before = total_after / (1 - discount)
            unit_cost = total_before / quantity
            derived.append("unit_cost (from total_cost_after_discount / (1 - discount) / quantity)")
        elif item.total_cost_before_discount is not None:
            unit_cost = item.total_cost_before_discount / quantity
            derived.append("unit_cost (from total_cost_before_discount / quantity)")

    if total_after is None and unit_cost is not None and quantity is not None:
        total_after = unit_cost * quantity * (1 - discount)
        derived.append("total_cost (from unit_cost * quantity * (1 - discount))")

    # If the model reported unit_cost, quantity, discount AND total_cost independently (i.e.
    # nothing above was derived), cross-check them against each other. A mismatch means the
    # vision/text pass misread one of the two numbers even though it reported high confidence
    # on both - this catches exactly that case deterministically instead of trusting self-rated
    # confidence alone.
    if stated_unit_cost is not None and stated_total_after is not None and quantity is not None:
        expected_total = stated_unit_cost * quantity * (1 - discount)
        if expected_total != 0 and abs(expected_total - stated_total_after) / abs(expected_total) > CONSISTENCY_TOLERANCE:
            confidence = min(confidence, 0.3)
            derived.append(
                f"confidence lowered: stated unit_cost * quantity * (1 - discount) = {expected_total:.2f}, "
                f"which disagrees with stated total_cost = {stated_total_after:.2f}"
            )

    return {
        "product_id": item.product_id,
        "product_name": item.product_name,
        "region": item.region,
        "quantity": quantity,
        "unit_cost": round(unit_cost, 2) if unit_cost is not None else None,
        "discount": item.discount,
        "total_cost": round(total_after, 2) if total_after is not None else None,
        "confidence": confidence,
        "reference": item.reference,
        "derived_fields": derived,
    }


def standardize_escalator(esc: RawEscalator) -> dict:
    return {
        "product_id": esc.product_id,
        "value": esc.value,
        "unit": esc.unit,
        "mechanism": esc.mechanism,
        "region": esc.region,
        "confidence": esc.confidence,
        "reference": esc.reference,
    }


# --------------------------------------------------------------------------------------
# 5. Orchestration + I/O
# --------------------------------------------------------------------------------------


def _dedup(records: list[dict], key_fn) -> list[dict]:
    """Collapse records that describe the same fact (e.g. the same clause read once from the
    text pass and again off a nearby rendered page in the image pass) down to the single
    highest-confidence copy, keeping first-seen order."""
    best: dict = {}
    order: list = []
    for record in records:
        key = key_fn(record)
        if key not in best:
            order.append(key)
            best[key] = record
        elif record["confidence"] > best[key]["confidence"]:
            best[key] = record
    return [best[key] for key in order]


def process_pdf(client: AzureOpenAI, deployment: str, pdf_path: Path) -> dict:
    text_pages, image_pages = classify_and_render(pdf_path)

    text_result = extract_from_text(client, deployment, text_pages)

    image_pages_b64 = [(page_number, preprocess_for_vision(pixmap)) for page_number, pixmap in image_pages]
    image_result = extract_from_images(client, deployment, image_pages_b64)

    merged = RawExtraction(
        line_items=text_result.line_items + image_result.line_items,
        escalators=text_result.escalators + image_result.escalators,
    )

    line_items = [standardize_line_item(item) for item in merged.line_items]
    escalators = [standardize_escalator(esc) for esc in merged.escalators]

    # Backstop filters in case the model doesn't fully follow the prompt's scoping rules:
    # a line item with no pricing data at all (e.g. a deployment-scope mention) isn't a priced
    # line, and an escalator with no value/mechanism at all isn't escalator data - it's noise
    # (typically prose that cross-references a schedule rather than stating a rate itself).
    line_items = [item for item in line_items
                  if any(item[f] is not None for f in ("quantity", "unit_cost", "discount", "total_cost"))]
    escalators = [esc for esc in escalators if esc["value"] is not None or esc["mechanism"] is not None]

    line_items = _dedup(line_items, lambda r: (r["product_id"] or r["product_name"], r["region"]))
    escalators = _dedup(escalators, lambda r: (r["product_id"], round(r["value"], 4) if r["value"] is not None else None,
                                                r["unit"], r["region"]))

    for item in line_items:
        if item["confidence"] < LOW_CONFIDENCE_THRESHOLD:
            print(f"  low confidence ({item['confidence']}): {item['product_name']} / {item['region']}", file=sys.stderr)

    return {"source_file": pdf_path.name, "line_items": line_items, "escalators": escalators}


def gather_pdf_paths(input_path: Path) -> list[Path]:
    if input_path.is_dir():
        return sorted(input_path.glob("*.pdf"))
    return [input_path]


def write_json(results: list[dict], output_path: Path) -> None:
    output_path.write_text(json.dumps(results, indent=2))


def write_csv(results: list[dict], output_path: Path) -> None:
    fieldnames = ["source_file", "record_type"] + sorted(set(LINE_ITEM_FIELDS) | set(ESCALATOR_FIELDS))
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            for item in result["line_items"]:
                row = dict(item)
                row["derived_fields"] = "; ".join(row["derived_fields"])
                writer.writerow({"source_file": result["source_file"], "record_type": "line_item", **row})
            for esc in result["escalators"]:
                writer.writerow({"source_file": result["source_file"], "record_type": "escalator", **esc})


CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS line_items (
    id SERIAL PRIMARY KEY,
    source_file TEXT NOT NULL,
    product_id TEXT,
    product_name TEXT NOT NULL,
    region TEXT,
    quantity NUMERIC,
    unit_cost NUMERIC,
    discount NUMERIC,
    total_cost NUMERIC,
    confidence NUMERIC,
    reference TEXT,
    derived_fields TEXT[],
    extracted_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS escalators (
    id SERIAL PRIMARY KEY,
    source_file TEXT NOT NULL,
    product_id TEXT,
    value NUMERIC,
    unit TEXT,
    mechanism TEXT,
    region TEXT,
    confidence NUMERIC,
    reference TEXT,
    extracted_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE escalators ADD COLUMN IF NOT EXISTS mechanism TEXT;
ALTER TABLE escalators ADD COLUMN IF NOT EXISTS product_id TEXT;
"""


def get_db_connection():
    load_dotenv()
    return psycopg2.connect(
        host=os.environ.get("DB_HOST", "localhost"),
        port=os.environ.get("DB_PORT", "5432"),
        dbname=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
    )


def write_db(results: list[dict]) -> None:
    """Append each run's standardized records to Postgres, keeping extracted_at as a history
    trail (e.g. to compare confidence/values across re-extractions) rather than upserting."""
    conn = get_db_connection()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(CREATE_TABLES_SQL)
            for result in results:
                source_file = result["source_file"]
                for item in result["line_items"]:
                    cur.execute(
                        """INSERT INTO line_items
                           (source_file, product_id, product_name, region, quantity, unit_cost,
                            discount, total_cost, confidence, reference, derived_fields)
                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                        (source_file, item["product_id"], item["product_name"], item["region"],
                         item["quantity"], item["unit_cost"], item["discount"], item["total_cost"],
                         item["confidence"], item["reference"], item["derived_fields"]),
                    )
                for esc in result["escalators"]:
                    cur.execute(
                        """INSERT INTO escalators (source_file, product_id, value, unit, mechanism, region, confidence, reference)
                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                        (source_file, esc["product_id"], esc["value"], esc["unit"], esc["mechanism"],
                         esc["region"], esc["confidence"], esc["reference"]),
                    )
    finally:
        conn.close()


def main() -> None:
    default_input = Path.home() / "Downloads" / "Software_Licence_and_Support_Agreement.pdf"

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, nargs="?", default=default_input,
                         help=f"Path to a contract PDF or a directory of PDFs (default: {default_input})")
    parser.add_argument("-o", "--output", type=Path, default=None,
                         help="Optional output file path (json/csv). By default results go to the "
                              "database and the terminal only - no file is written unless this is set.")
    parser.add_argument("--format", choices=["json", "csv"], help="Output format (inferred from --output extension if omitted)")
    parser.add_argument("--no-db", action="store_true", help="Skip writing to the Postgres database")
    args = parser.parse_args()

    pdf_paths = gather_pdf_paths(args.input)
    if not pdf_paths:
        print(f"No PDFs found at {args.input}", file=sys.stderr)
        sys.exit(1)

    client, deployment = build_client()

    results = []
    for pdf_path in pdf_paths:
        print(f"Processing {pdf_path.name}...", file=sys.stderr)
        try:
            results.append(process_pdf(client, deployment, pdf_path))
        except Exception as e:
            print(f"  error: {e}", file=sys.stderr)

    print(json.dumps(results, indent=2))

    if args.output:
        output_format = args.format or ("csv" if args.output.suffix == ".csv" else "json")
        if output_format == "csv":
            write_csv(results, args.output)
        else:
            write_json(results, args.output)
        print(f"Wrote {len(results)} result(s) to {args.output}", file=sys.stderr)

    if not args.no_db:
        write_db(results)
        total_items = sum(len(r["line_items"]) for r in results)
        total_escalators = sum(len(r["escalators"]) for r in results)
        print(f"Wrote {total_items} line item(s) and {total_escalators} escalator(s) to the database", file=sys.stderr)


if __name__ == "__main__":
    main()
