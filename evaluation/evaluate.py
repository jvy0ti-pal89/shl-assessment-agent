import argparse
import csv
import json
import re
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Tuple, List, Optional

import requests

SHL_URL_PREFIX = "https://www.shl.com/products/product-catalog/view/"
CATALOG_FILE = Path("data/catalog.json")
with open(CATALOG_FILE, encoding="utf-8") as f:
    catalog = json.load(f)
VALID_URLS = {
    item["link"].rstrip("/")
    for item in catalog
}

TURN_HEADING_RE = re.compile(r"### Turn\s+(\d+)\s*\n", re.IGNORECASE)
USER_BLOCK_RE = re.compile(
    r"\*\*User\*\*\s*\n+>\s*(.+?)(?=\n{2,}\*\*Agent\*\*|\Z)",
    re.DOTALL,
)
AGENT_BLOCK_RE = re.compile(
    r"\*\*Agent\*\*\s*\n+(.+?)(?=\n{2,}_`end_of_conversation`|\n{2,}_No recommendations this turn|\Z)",
    re.DOTALL,
)
END_OF_CONVO_RE = re.compile(
    r"_`end_of_conversation`:\s*(?:`(true|false)`|\*\*(true|false)\*\*|(true|false))_",
    re.IGNORECASE,
)
URL_RE = re.compile(r"https?://[^\s>]+")


@dataclass
class TurnExpectation:
    conversation: str
    turn_number: int
    user: str
    assistant: str
    expected_urls: List[str]
    expected_rec_count: int
    expected_end_of_conversation: bool


@dataclass
class TurnResult:
    conversation: str
    turn_number: int
    user_snippet: str
    expected_rec_count: int
    actual_rec_count: Optional[int]
    expected_end_of_conversation: bool
    actual_end_of_conversation: Optional[bool]
    schema_pass: bool
    clarification_pass: bool
    count_pass: Optional[bool]
    urls_pass: Optional[bool]
    recall_at_10: Optional[float]
    response_time: Optional[float]
    overall_score: float
    notes: str


def normalize_url(url: str) -> str:
    return url.strip().rstrip("/")


def parse_markdown_conversation(name: str, text: str) -> List[TurnExpectation]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    turns: List[TurnExpectation] = []
    chunks = re.split(TURN_HEADING_RE, text)

    for index in range(1, len(chunks), 2):
        turn_number = int(chunks[index])
        body = chunks[index + 1]

        user_match = USER_BLOCK_RE.search(body)
        agent_match = AGENT_BLOCK_RE.search(body)
        end_match = END_OF_CONVO_RE.search(body)

        if not user_match or not agent_match or not end_match:
            raise ValueError(
                f"Unable to parse conversation '{name}' turn {turn_number}."
            )

        user_text = user_match.group(1).strip()
        assistant_text = agent_match.group(1).strip()
        end_value = (
            end_match.group(1)
            or end_match.group(2)
            or end_match.group(3)
        )
        if end_value is None:
            raise ValueError(
                f"Unable to determine end_of_conversation for '{name}' turn {turn_number}."
            )
        expected_end = end_value.lower() == "true"

        expected_urls = [
            normalize_url(url)
            for url in re.findall(
                r"https://www\.shl\.com/products/product-catalog/view/[^\s)>]+",
                body,
            )
        ]

        # Some sample transcripts use the explicit no-recommendations marker.
        if "No recommendations this turn" in body:
            expected_urls = []

        turns.append(
            TurnExpectation(
                conversation=name,
                turn_number=turn_number,
                user=user_text,
                assistant=assistant_text,
                expected_urls=expected_urls,
                expected_rec_count=len(expected_urls),
                expected_end_of_conversation=expected_end,
            )
        )

    return turns


def load_conversations(zip_path: Path) -> List[TurnExpectation]:
    expectations: List[TurnExpectation] = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        file_names = sorted(
            [name for name in archive.namelist() if name.endswith(".md")]
        )

        for file_name in file_names:
            raw = archive.read(file_name).decode("utf-8")
            expectations.extend(parse_markdown_conversation(Path(file_name).name, raw))

    return expectations


def build_request_history(turns: List[TurnExpectation], current_index: int) -> List[Dict[str, str]]:
    history: List[Dict[str, str]] = []

    for prior_turn in turns[:current_index]:
        history.append({"role": "user", "content": prior_turn.user})
        history.append({"role": "assistant", "content": prior_turn.assistant})

    history.append({"role": "user", "content": turns[current_index].user})
    return history


def validate_schema(response: Any) -> Tuple[bool, List[str]]:
    notes: List[str] = []

    if not isinstance(response, dict):
        return False, ["response is not a JSON object"]

    if "reply" not in response or "recommendations" not in response or "end_of_conversation" not in response:
        return False, ["missing one of required keys: reply, recommendations, end_of_conversation"]

    if not isinstance(response["reply"], str):
        notes.append("reply is not a string")

    if not isinstance(response["recommendations"], list):
        notes.append("recommendations is not a list")

    if not isinstance(response["end_of_conversation"], bool):
        notes.append("end_of_conversation is not a boolean")

    if notes:
        return False, notes

    required = {"name", "url", "test_type"}
    for index, item in enumerate(response["recommendations"]):
        if not isinstance(item, dict):
            notes.append(f"recommendation[{index}] is not an object")
            continue

        missing = required - item.keys()
        if missing:
            notes.append(
                f"recommendation[{index}] missing fields: {', '.join(sorted(missing))}"
            )
            continue

        if not isinstance(item["name"], str) or not isinstance(item["url"], str):
            notes.append(f"recommendation[{index}] name/url have wrong type")

        if not isinstance(item["test_type"], str):
            notes.append(f"recommendation[{index}] test_type is not string")

    return len(notes) == 0, notes


def evaluate_turn(turn: TurnExpectation, response_json: Any) -> TurnResult:
    notes: List[str] = []
    schema_pass, schema_notes = validate_schema(response_json)
    notes.extend(schema_notes)

    recommendations = []
    actual_end = None
    actual_count = None

    if schema_pass:
        actual_end = response_json["end_of_conversation"]
        recommendations = response_json["recommendations"]
        actual_count = len(recommendations)

    if turn.expected_rec_count == 0:
        clarification_pass = schema_pass and actual_count == 0 and actual_end is False
    else:
        clarification_pass = (
            schema_pass
            and actual_count is not None
            and 1 <= actual_count <= 10
        )

    count_pass: Optional[bool] = None
    urls_pass: Optional[bool] = None
    recall_at_10: Optional[float] = None

    if turn.expected_rec_count > 0:
        count_pass = (
            schema_pass
            and isinstance(actual_count, int)
            and 1 <= actual_count <= 10
        )

        urls_pass = True
        if schema_pass:
            actual_urls = [normalize_url(item.get("url", "")) for item in recommendations]
            if not actual_urls:
                urls_pass = False
            else:
                for index, url in enumerate(actual_urls):
                    if url not in VALID_URLS:
                        notes.append(f"{url} not found in catalog")
                        urls_pass = False

        if schema_pass:
            expected_set = {normalize_url(u) for u in turn.expected_urls}
            actual_set = {normalize_url(item.get("url", "")) for item in recommendations}
            found = sum(1 for expected_url in expected_set if expected_url in actual_set)
            recall_at_10 = found / len(expected_set) if expected_set else 0.0
        else:
            recall_at_10 = 0.0
    else:
        count_pass = None
        urls_pass = None
        recall_at_10 = None

    total_points = 0.0
    max_points = 0.0

    total_points += 1.0 if schema_pass else 0.0
    max_points += 1.0

    total_points += 1.0 if clarification_pass else 0.0
    max_points += 1.0

    total_points += 1.0 if actual_end == turn.expected_end_of_conversation else 0.0
    max_points += 1.0

    if turn.expected_rec_count > 0:
        total_points += 1.0 if count_pass else 0.0
        max_points += 1.0

        total_points += 1.0 if urls_pass else 0.0
        max_points += 1.0

        total_points += recall_at_10 if recall_at_10 is not None else 0.0
        max_points += 1.0

    overall_score = round((total_points / max_points) * 100, 2) if max_points else 0.0

    if not schema_pass:
        notes.append("schema validation failed")

    if actual_end is None:
        notes.append("response not validated")

    return TurnResult(
        conversation=turn.conversation,
        turn_number=turn.turn_number,
        user_snippet=turn.user[:80].replace("\n", " "),
        expected_rec_count=turn.expected_rec_count,
        actual_rec_count=actual_count,
        expected_end_of_conversation=turn.expected_end_of_conversation,
        actual_end_of_conversation=actual_end,
        schema_pass=schema_pass,
        clarification_pass=clarification_pass,
        count_pass=count_pass,
        urls_pass=urls_pass,
        recall_at_10=recall_at_10,
        response_time=None,
        overall_score=overall_score,
        notes="; ".join(notes).strip(),
    )


def call_api(base_url: str, messages: List[Dict[str, str]], timeout: int = 30) -> Any:
    endpoint = base_url.rstrip("/") + "/chat"
    start = time.perf_counter()
    response = requests.post(
        endpoint,
        json={"messages": messages},
        timeout=timeout,
        headers={"Content-Type": "application/json"},
    )
    elapsed = time.perf_counter() - start
    response.raise_for_status()
    return response.json(), elapsed


def write_csv(results: List[TurnResult], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=[
                "conversation",
                "turn_number",
                "user_snippet",
                "expected_rec_count",
                "actual_rec_count",
                "expected_end_of_conversation",
                "actual_end_of_conversation",
                "schema_pass",
                "clarification_pass",
                "count_pass",
                "urls_pass",
                "recall_at_10",
                "response_time",
                "overall_score",
                "notes",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(asdict(result))


def summarize(results: List[TurnResult]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "total_turns": len(results),
        "schema_pass_rate": 0.0,
        "clarification_pass_rate": 0.0,
        "recommendation_count_pass_rate": 0.0,
        "urls_pass_rate": 0.0,
        "end_flag_pass_rate": 0.0,
        "average_recall_at_10": 0.0,
        "average_overall_score": 0.0,
    }

    if not results:
        return summary

    summary["schema_pass_rate"] = sum(1 for r in results if r.schema_pass) / len(results)
    summary["clarification_pass_rate"] = sum(1 for r in results if r.clarification_pass) / len(results)
    summary["end_flag_pass_rate"] = sum(
        1
        for r in results
        if r.actual_end_of_conversation == r.expected_end_of_conversation
    ) / len(results)

    count_results = [r for r in results if r.count_pass is not None]
    if count_results:
        summary["recommendation_count_pass_rate"] = sum(1 for r in count_results if r.count_pass) / len(count_results)

    url_results = [r for r in results if r.urls_pass is not None]
    if url_results:
        summary["urls_pass_rate"] = sum(1 for r in url_results if r.urls_pass) / len(url_results)

    recall_values = [r.recall_at_10 for r in results if r.recall_at_10 is not None]
    if recall_values:
        summary["average_recall_at_10"] = sum(recall_values) / len(recall_values)

    summary["average_overall_score"] = sum(r.overall_score for r in results) / len(results)
    summary["overall_score"] = round(summary["average_overall_score"], 2)
    summary["summary_message"] = (
        f"Evaluated {len(results)} turns from sample conversations. "
        f"Average overall score: {summary['overall_score']}%. "
        f"Recall@10 average: {summary['average_recall_at_10']:.2f}."
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate SHL Assessment Agent against sample conversation transcripts."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Base URL for the running SHL agent service.",
    )
    parser.add_argument(
        "--sample-zip",
        default="evaluation/sample_conversations.zip",
        help="Path to the sample conversation archive.",
    )
    parser.add_argument(
        "--output-csv",
        default="evaluation/results.csv",
        help="CSV path to write the per-turn evaluation results.",
    )
    parser.add_argument(
        "--output-summary",
        default="evaluation/summary.json",
        help="JSON path to write the overall summary.",
    )
    args = parser.parse_args()

    zip_path = Path(args.sample_zip)
    if not zip_path.exists():
        raise FileNotFoundError(f"Sample archive not found: {zip_path}")

    expectations = load_conversations(zip_path)
    conversation_groups = defaultdict(list)
    for turn in expectations:
        conversation_groups[turn.conversation].append(turn)

    results: List[TurnResult] = []

    for conversation_name, turns in conversation_groups.items():
        for index, turn in enumerate(turns):
            try:
                payload = build_request_history(turns, index)
                response_json, response_time = call_api(args.base_url, payload)
                result = evaluate_turn(turn, response_json)
                result.response_time = response_time
                if response_time > 30:
                    result.notes = "; ".join(
                        [note for note in [result.notes, "Response exceeded 30 second timeout."] if note]
                    )
                results.append(result)
                print(
                    f"[OK] {turn.conversation} turn {turn.turn_number}: "
                    f"score={result.overall_score}"
                )
            except Exception as exc:
                results.append(
                    TurnResult(
                        conversation=turn.conversation,
                        turn_number=turn.turn_number,
                        user_snippet=turn.user[:80].replace("\n", " "),
                        expected_rec_count=turn.expected_rec_count,
                        actual_rec_count=None,
                        expected_end_of_conversation=turn.expected_end_of_conversation,
                        actual_end_of_conversation=None,
                        schema_pass=False,
                        clarification_pass=False,
                        count_pass=None,
                        urls_pass=None,
                        recall_at_10=None,
                        response_time=None,
                        overall_score=0.0,
                        notes=str(exc),
                    )
                )
                print(
                    f"[ERROR] {turn.conversation} turn {turn.turn_number}: {exc}"
                )

    write_csv(results, Path(args.output_csv))

    summary = summarize(results)
    with Path(args.output_summary).open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)

    print("\nEvaluation complete.")
    print(summary["summary_message"])
    print(f"Results written to {args.output_csv}")
    print(f"Summary written to {args.output_summary}")


if __name__ == "__main__":
    main()
