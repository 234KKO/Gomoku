import json
import subprocess
import sys

from wuziqi_detector.offbeat_book import promote_white_offbeat_book
from wuziqi_detector.opening_book import AntiBookEntry


def _write_jsonl(path, rows):
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_promote_white_offbeat_book_writes_verified_counter_rows(tmp_path):
    pending_path = tmp_path / "white_surprise_book_pending.jsonl"
    output_path = tmp_path / "white_offbeat_book.jsonl"
    _write_jsonl(
        pending_path,
        [
            {
                "prefix": "h8i9j8h7i10",
                "reply": "i7",
                "color": "white",
                "weight": 150,
                "source": "white_surprise:fixture",
                "verified": False,
                "category": "safe",
                "popularity_count": 0,
                "eval_gap": 0,
                "risk": "safe",
                "final_score": 110,
                "black_eval": "625",
                "opening": "恒星",
            },
            {
                "prefix": "h8i9j8h7i10",
                "reply": "i8",
                "color": "white",
                "weight": 150,
                "source": "white_surprise:fixture",
                "verified": False,
                "category": "safe",
                "popularity_count": 1,
                "eval_gap": 220,
                "risk": "safe",
                "final_score": -146,
                "black_eval": "630",
            },
            {
                "prefix": "h8i9j8i8i10",
                "reply": "h10",
                "color": "white",
                "weight": 150,
                "source": "white_surprise:fixture",
                "verified": False,
                "category": "safe",
                "popularity_count": 1,
                "eval_gap": 47,
                "risk": "safe",
                "final_score": 29,
                "black_eval": "665",
            },
        ],
    )

    summary = promote_white_offbeat_book(
        [pending_path],
        output_path,
        anti_entries=[
            AntiBookEntry(
                prefix="h8i9j8i8i10",
                bad_move="h10",
                reason="known_loss",
                black_eval="+M33",
                source="fixture",
            )
        ],
        promotion_weight=180,
    )

    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert summary.seen == 3
    assert summary.promoted == 1
    assert summary.skipped_anti_book == 1
    assert rows == [
        {
            "prefix": "h8i9j8h7i10",
            "reply": "i7",
            "color": "white",
            "weight": 180,
            "source": "white_offbeat:white_surprise:fixture",
            "verified": True,
            "category": "safe",
            "popularity_count": 0,
            "eval_gap": 0,
            "risk": "safe",
            "final_score": 110,
            "black_eval": "625",
            "promotion": "white_offbeat",
            "verification": str(pending_path).replace("\\", "/"),
            "opening": "恒星",
        }
    ]


def test_promote_white_offbeat_book_preserves_existing_rows_and_skips_duplicates(tmp_path):
    pending_path = tmp_path / "batch_pending.jsonl"
    output_path = tmp_path / "white_offbeat_book.jsonl"
    existing = {
        "prefix": "h8i9j8h7i10",
        "reply": "i7",
        "color": "white",
        "weight": 180,
        "source": "white_offbeat:old",
        "verified": True,
    }
    _write_jsonl(output_path, [existing])
    _write_jsonl(
        pending_path,
        [
            {
                "prefix": "h8i9j8h7i10",
                "reply": "i7",
                "color": "white",
                "source": "white_surprise:new",
                "category": "safe",
                "popularity_count": 0,
                "eval_gap": 0,
                "risk": "safe",
                "final_score": 90,
                "black_eval": "600",
            },
            {
                "prefix": "h8i9j8h7i10",
                "reply": "h10",
                "color": "white",
                "source": "white_surprise:new",
                "category": "safe",
                "popularity_count": 0,
                "eval_gap": 0,
                "risk": "safe",
                "final_score": 80,
                "black_eval": "610",
            },
        ],
    )

    summary = promote_white_offbeat_book([pending_path], output_path)

    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert summary.existing == 1
    assert summary.promoted == 1
    assert summary.skipped_existing == 1
    assert rows[0] == existing
    assert rows[1]["prefix"] == "h8i9j8h7i10"
    assert rows[1]["reply"] == "h10"


def test_promote_offbeat_book_cli_help():
    result = subprocess.run(
        [sys.executable, "promote_offbeat_book.py", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Promote safe white-surprise candidates" in result.stdout
    assert "--pending-glob" in result.stdout
