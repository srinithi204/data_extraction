#!/usr/bin/env python3
"""Extract product, discount, cost and escalator details from contract PDFs using Azure OpenAI."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AzureOpenAI
from pypdf import PdfReader

MAX_CHARS = 100_000  # keep well within the model's context window

SCHEMA_INSTRUCTIONS = """You are extracting structured data from a commercial contract.
Read the contract text and return ONLY a JSON object with this exact shape:

{
  "line_items": [
    {
      "product_name": string,
      "product_description": string or null,
      "quantity": number or null,
      "unit_cost": number or null,
      "discount": string or null,
      "cost": number or null,
      "escalator": string or null
    }
  ]
}

Rules:
- One entry per distinct product/line item in the contract.
- "discount" is the discount terms for that line item (percentage or amount), as stated in the contract.
- "cost" is the final/net cost for that line item after discount, if stated; otherwise the listed cost.
- "escalator" is any price escalation clause tied to that line item (e.g. "3% annual increase"), or the
  contract-wide escalator if it applies to all items and none is specified per item.
- If a field is not present in the contract, use null. Do not invent values.
- Return valid JSON only, no commentary.
"""


def extract_text_from_pdf(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    if len(text) > MAX_CHARS:
        print(f"  warning: {pdf_path.name} text truncated to {MAX_CHARS} chars", file=sys.stderr)
        text = text[:MAX_CHARS]
    return text


def build_client() -> tuple[AzureOpenAI, str]:
    load_dotenv()
    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
    api_key = os.environ["AZURE_OPENAI_API_KEY"]
    api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
    deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
    client = AzureOpenAI(azure_endpoint=endpoint, api_key=api_key, api_version=api_version)
    return client, deployment


def extract_fields(client: AzureOpenAI, deployment: str, contract_text: str) -> dict:
    response = client.chat.completions.create(
        model=deployment,
        response_format={"type": "json_object"},
        temperature=0,
        messages=[
            {"role": "system", "content": SCHEMA_INSTRUCTIONS},
            {"role": "user", "content": contract_text},
        ],
    )
    return json.loads(response.choices[0].message.content)


def process_pdf(client: AzureOpenAI, deployment: str, pdf_path: Path) -> dict:
    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        raise ValueError("no extractable text (contract may be a scanned image)")
    result = extract_fields(client, deployment, text)
    result["source_file"] = pdf_path.name
    return result


def gather_pdf_paths(input_path: Path) -> list[Path]:
    if input_path.is_dir():
        return sorted(input_path.glob("*.pdf"))
    return [input_path]


def write_json(results: list[dict], output_path: Path) -> None:
    output_path.write_text(json.dumps(results, indent=2))


def write_csv(results: list[dict], output_path: Path) -> None:
    fieldnames = [
        "source_file",
        "product_name",
        "product_description",
        "quantity",
        "unit_cost",
        "discount",
        "cost",
        "escalator",
    ]
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            for item in result.get("line_items", []):
                row = {"source_file": result["source_file"], **item}
                writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Path to a contract PDF or a directory of PDFs")
    parser.add_argument("-o", "--output", type=Path, default=Path("output.json"), help="Output file path")
    parser.add_argument("--format", choices=["json", "csv"], help="Output format (inferred from --output extension if omitted)")
    args = parser.parse_args()

    output_format = args.format or ("csv" if args.output.suffix == ".csv" else "json")

    pdf_paths = gather_pdf_paths(args.input)
    if not pdf_paths:
        print(f"No PDFs found at {args.input}", file=sys.stderr)
        sys.exit(1)

    client, deployment = build_client()

    results = []
    for pdf_path in pdf_paths:
        print(f"Processing {pdf_path.name}...")
        try:
            results.append(process_pdf(client, deployment, pdf_path))
        except Exception as e:
            print(f"  error: {e}", file=sys.stderr)

    if output_format == "csv":
        write_csv(results, args.output)
    else:
        write_json(results, args.output)

    print(f"Wrote {len(results)} result(s) to {args.output}")


if __name__ == "__main__":
    main()
