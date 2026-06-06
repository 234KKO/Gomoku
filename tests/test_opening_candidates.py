import json

from wuziqi_detector.opening_candidates import (
    EXPECTED_OPENINGS_26,
    OpeningCandidate,
    load_opening_candidates,
    opening_candidate_summary,
)


def test_load_opening_candidates_uses_standard_white2_for_direct_opening(tmp_path):
    path = tmp_path / "opening_26_candidates.jsonl"
    path.write_text(
        json.dumps(
            {
                "opening": "寒星",
                "family": "direct",
                "black3": "h10",
                "white4": "i10",
                "black5": "g8",
                "verdict": "black_win",
                "source": "user_opening_26_text",
                "verified": False,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    candidates = load_opening_candidates(path)

    assert candidates == [
        OpeningCandidate(
            opening="寒星",
            family="direct",
            black3="h10",
            white2="h9",
            white4="i10",
            black5="g8",
            verdict="black_win",
            source="user_opening_26_text",
            verified=False,
            note="",
        )
    ]
    assert candidates[0].prefix_after_black5 == "h8h9h10i10g8"


def test_load_opening_candidates_uses_standard_white2_for_indirect_opening(tmp_path):
    path = tmp_path / "opening_26_candidates.jsonl"
    path.write_text(
        json.dumps(
            {
                "opening": "长星",
                "family": "indirect",
                "black3": "j10",
                "white4": "h9",
                "black5": "j8",
                "verdict": "balanced",
                "source": "user_opening_26_text",
                "verified": False,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    candidates = load_opening_candidates(path)

    assert candidates[0].white2 == "i9"
    assert candidates[0].prefix_after_black5 == "h8i9j10h9j8"


def test_load_opening_candidates_expands_black5_lists(tmp_path):
    path = tmp_path / "opening_26_candidates.jsonl"
    path.write_text(
        json.dumps(
            {
                "opening": "花月",
                "family": "direct",
                "black3": "i9",
                "white4": "i8",
                "black5": ["g7", "i7", "j7"],
                "verdict": "black_win",
                "source": "user_opening_26_text",
                "verified": False,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    candidates = load_opening_candidates(path)

    assert [candidate.black5 for candidate in candidates] == ["g7", "i7", "j7"]
    assert [candidate.prefix_after_black5 for candidate in candidates] == [
        "h8h9i9i8g7",
        "h8h9i9i8i7",
        "h8h9i9i8j7",
    ]


def test_opening_candidate_summary_reports_missing_openings():
    candidates = [
        OpeningCandidate("寒星", "direct", "h10", "h9", "i10", "g8", "black_win", "test", False),
        OpeningCandidate("长星", "indirect", "j10", "i9", "h9", "j8", "balanced", "test", False),
    ]

    summary = opening_candidate_summary(candidates)

    assert summary["total_candidates"] == 2
    assert summary["present_openings"] == ["寒星", "长星"]
    assert "游星" in summary["missing_openings"]
    assert "彗星" in summary["missing_openings"]
    assert set(summary["missing_openings"]) == set(EXPECTED_OPENINGS_26) - {"寒星", "长星"}
