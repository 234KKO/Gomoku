import json

from wuziqi_detector.engine import EngineAnalysis, EngineLine, EngineSettings
from wuziqi_detector.game_logic import BLACK, EMPTY, WHITE
from wuziqi_detector.opening_book import code_to_move, sequence_to_moves
from wuziqi_detector.opening_candidates import OpeningCandidate
from wuziqi_detector.renjunet import RenjuNetGame
from wuziqi_detector.white_surprise_book import (
    WhiteSurpriseFilter,
    WhiteSurpriseCandidate,
    WhiteSurprisePrefix,
    evaluate_safe_candidate,
    generate_white_surprise_candidates,
    make_white_surprise_confirm_jobs,
    prefixes_from_opening_candidates,
    write_white_surprise_pending,
    write_white_surprise_confirm_jobs,
)


def _analysis(move, eval_text="0"):
    return EngineAnalysis(
        move=move,
        lines=[EngineLine(depth="12", eval_text=eval_text, pv=[move])] if move is not None else [],
        candidates=[move] if move is not None else [],
    )


def _renjunet_game(game_id, prefix, reply):
    moves = sequence_to_moves(prefix)
    moves.append(code_to_move(reply))
    history = [
        (row, col, BLACK if index % 2 == 0 else WHITE)
        for index, (row, col) in enumerate(moves)
    ]
    return RenjuNetGame(game_id, {}, "", history)


def test_prefixes_from_opening_candidates_use_prefix_after_black5():
    candidates = [
        OpeningCandidate("cold", "direct", "h10", "h9", "i10", "g8", "black_win", "user", False),
        OpeningCandidate("long", "indirect", "j10", "i9", "h9", "j8", "balanced", "user", False),
    ]

    prefixes = prefixes_from_opening_candidates(candidates, verdicts={"balanced"})

    assert prefixes == [
        WhiteSurprisePrefix(
            id="h8i9j10h9j8",
            opening="long",
            source="user",
            prefix="h8i9j10h9j8",
            verdict="balanced",
        )
    ]


def test_generate_candidates_finds_low_popularity_safe_reply():
    prefix = WhiteSurprisePrefix(
        id="cold-1",
        opening="cold",
        source="fixture",
        prefix="h8h9h10i10g8",
        verdict="black_win",
    )
    low_move = code_to_move("i9")
    rapfi_move = code_to_move("f8")
    popular_move = code_to_move("g9")

    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            if own_color == WHITE:
                return EngineAnalysis(
                    move=rapfi_move,
                    lines=[EngineLine(depth="10", eval_text="0", pv=[rapfi_move])],
                    candidates=[popular_move],
                )
            if board[low_move] == WHITE:
                return _analysis(code_to_move("j9"), "25")
            if board[rapfi_move] == WHITE:
                return _analysis(code_to_move("e8"), "+M11")
            return _analysis(code_to_move("g10"), "+M7")

    games = [
        _renjunet_game("1", prefix.prefix, "g9"),
        _renjunet_game("2", prefix.prefix, "g9"),
        _renjunet_game("3", prefix.prefix, "i9"),
    ]

    results = generate_white_surprise_candidates(
        [prefix],
        FakeEngine(),
        EngineSettings(),
        games=games,
        max_candidates=3,
        low_popularity_max=1,
        renjunet_high_candidates=1,
        renjunet_low_candidates=1,
    )

    safe = [result for result in results if result.category == "safe"]
    assert [result.reply for result in safe] == ["i9"]
    assert safe[0].popularity_count == 1
    assert safe[0].sources == ("renjunet_low",)
    assert safe[0].black_eval == "25"

    categories_by_reply = {result.reply: result.category for result in results}
    assert categories_by_reply["f8"] == "poison"
    assert categories_by_reply["g9"] == "poison"


def test_generate_candidates_marks_longest_survival_when_every_reply_is_poison():
    prefix = WhiteSurprisePrefix(
        id="cold-2",
        opening="cold",
        source="fixture",
        prefix="h8h9h10i10g8",
        verdict="black_win",
    )
    short_loss = code_to_move("f8")
    long_loss = code_to_move("i9")

    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            if own_color == WHITE:
                return EngineAnalysis(
                    move=short_loss,
                    lines=[EngineLine(depth="10", eval_text="0", pv=[short_loss])],
                    candidates=[long_loss],
                )
            if board[long_loss] == WHITE:
                return _analysis(code_to_move("j9"), "+M13")
            return _analysis(code_to_move("e8"), "+M5")

    results = generate_white_surprise_candidates(
        [prefix],
        FakeEngine(),
        EngineSettings(),
        games=[],
        max_candidates=2,
        low_popularity_max=1,
    )

    categories_by_reply = {result.reply: result.category for result in results}
    assert categories_by_reply["f8"] == "poison"
    assert categories_by_reply["i9"] == "longest_survival"


def test_write_pending_outputs_only_low_popularity_safe_rows(tmp_path):
    prefix = WhiteSurprisePrefix(
        id="cold-1",
        opening="cold",
        source="fixture",
        prefix="h8h9h10i10g8",
        verdict="black_win",
    )
    safe_low = code_to_move("i9")
    safe_popular = code_to_move("g9")

    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            if own_color == WHITE:
                return EngineAnalysis(
                    move=safe_popular,
                    lines=[EngineLine(depth="10", eval_text="0", pv=[safe_popular])],
                    candidates=[safe_low],
                )
            return _analysis(code_to_move("j9"), "0")

    games = [
        _renjunet_game("1", prefix.prefix, "g9"),
        _renjunet_game("2", prefix.prefix, "g9"),
        _renjunet_game("3", prefix.prefix, "i9"),
    ]
    results = generate_white_surprise_candidates(
        [prefix],
        FakeEngine(),
        EngineSettings(),
        games=games,
        max_candidates=2,
        low_popularity_max=1,
    )
    output = tmp_path / "white_surprise_book_pending.jsonl"

    written_count = write_white_surprise_pending(output, results, max_popularity=1)

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert written_count == 1
    assert rows == [
        {
            "prefix": "h8h9h10i10g8",
            "reply": "i9",
            "color": "white",
            "weight": 150,
            "source": "white_surprise:cold:fixture",
            "verified": False,
            "category": "safe",
            "popularity_count": 1,
            "popularity_rank": 2,
            "candidate_sources": ["rapfi_candidate", "renjunet_low"],
            "white_eval": 0,
            "top_eval": 0,
            "eval_gap": 0,
            "risk": "unknown",
            "risk_eval": None,
            "surprise_score": 0,
            "complexity_score": 0,
            "final_score": 0,
            "black_reply": "j9",
            "black_eval": "0",
            "forced_mate_distance": None,
            "opening": "cold",
            "opening_verdict": "black_win",
        }
    ]


def test_build_arg_parser_accepts_white_surprise_defaults():
    from white_surprise_book import build_arg_parser

    args = build_arg_parser().parse_args(
        [
            "--candidates",
            "data/books/opening_26_candidates.jsonl",
            "--output",
            "data/books/white_surprise_book_pending.jsonl",
            "--limit",
            "5",
        ]
    )

    assert args.candidates == "data/books/opening_26_candidates.jsonl"
    assert args.output == "data/books/white_surprise_book_pending.jsonl"
    assert args.limit == 5
    assert args.black_timeout_ms == 7000
    assert args.confirm_jobs_output == "data/selfplay/jobs_white_surprise_confirm.jsonl"
    assert args.risk_timeout_ms == 7000
    assert args.max_eval_gap == 80


def test_evaluate_safe_candidate_scores_eval_gap_risk_and_surprise():
    prefix = WhiteSurprisePrefix(
        id="cold-1",
        opening="cold",
        source="fixture",
        prefix="h8h9h10i10g8",
        verdict="black_win",
    )
    safe_move = code_to_move("i9")
    top_move = code_to_move("f8")

    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            if own_color == WHITE and board[safe_move] == EMPTY:
                return EngineAnalysis(
                    move=top_move,
                    lines=[EngineLine(depth="10", eval_text="-120", pv=[top_move])],
                    candidates=[top_move, safe_move],
                )
            if own_color == BLACK:
                return _analysis(code_to_move("j9"), "22")
            return _analysis(code_to_move("k9"), "-140")

    result = evaluate_safe_candidate(
        prefix,
        reply="i9",
        engine=FakeEngine(),
        settings=EngineSettings(),
        popularity_count=1,
        popularity_rank=7,
        low_popularity_max=2,
        risk_timeout_ms=7000,
    )

    assert result.white_eval == -140
    assert result.top_eval == -120
    assert result.eval_gap == 20
    assert result.risk == "safe"
    assert result.risk_eval == -140
    assert result.surprise_score > 0
    assert result.complexity_score > 0
    assert result.final_score > 0


def test_evaluate_safe_candidate_marks_two_step_forced_loss_as_risky():
    prefix = WhiteSurprisePrefix(
        id="cold-1",
        opening="cold",
        source="fixture",
        prefix="h8h9h10i10g8",
        verdict="black_win",
    )
    safe_move = code_to_move("i9")

    class FakeEngine:
        def analyze(self, board, own_color, settings, timeout_ms, move_history=None, time_left_ms=None):
            if own_color == WHITE and board[safe_move] == EMPTY:
                return _analysis(safe_move, "-100")
            if own_color == BLACK:
                return _analysis(code_to_move("j9"), "15")
            return _analysis(code_to_move("k9"), "-M9")

    result = evaluate_safe_candidate(
        prefix,
        reply="i9",
        engine=FakeEngine(),
        settings=EngineSettings(),
        popularity_count=0,
        popularity_rank=None,
        low_popularity_max=1,
    )

    assert result.risk == "two_step_forced_loss"
    assert result.risk_eval is None
    assert result.final_score < 0


def test_make_and_write_confirm_jobs_filters_by_score_gap_and_risk(tmp_path):
    prefix = WhiteSurprisePrefix(
        id="cold-1",
        opening="cold",
        source="fixture",
        prefix="h8h9h10i10g8",
        verdict="black_win",
    )

    candidates = [
        WhiteSurpriseFilter(
            prefix=prefix,
            reply="i9",
            white_eval=-140,
            top_eval=-120,
            eval_gap=20,
            risk="safe",
            risk_eval=-140,
            surprise_score=40,
            complexity_score=25,
            final_score=45,
        ),
        WhiteSurpriseFilter(
            prefix=prefix,
            reply="f8",
            white_eval=-300,
            top_eval=-120,
            eval_gap=180,
            risk="safe",
            risk_eval=-300,
            surprise_score=10,
            complexity_score=10,
            final_score=-160,
        ),
        WhiteSurpriseFilter(
            prefix=prefix,
            reply="g7",
            white_eval=-150,
            top_eval=-120,
            eval_gap=30,
            risk="two_step_forced_loss",
            risk_eval=None,
            surprise_score=80,
            complexity_score=20,
            final_score=-930,
        ),
    ]

    jobs = make_white_surprise_confirm_jobs(
        candidates,
        max_eval_gap=60,
        min_final_score=0,
        max_plies=36,
        timeout_ms=3000,
    )

    assert jobs == [
        {
            "id": "confirm-white-surprise-h8h9h10i10g8-i9",
            "source": "white_surprise:fixture:score_45_gap_20",
            "prefix": "h8h9h10i10g8i9",
            "max_plies": 36,
            "timeout_ms": 3000,
        }
    ]

    output = tmp_path / "jobs_white_surprise_confirm.jsonl"
    written_count = write_white_surprise_confirm_jobs(output, jobs)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert written_count == 1
    assert rows == jobs


def test_write_pending_excludes_second_pass_forced_loss(tmp_path):
    prefix = WhiteSurprisePrefix(
        id="cold-1",
        opening="cold",
        source="fixture",
        prefix="h8h9h10i10g8",
        verdict="black_win",
    )
    candidate = WhiteSurpriseCandidate(
        prefix=prefix,
        reply="i9",
        category="safe",
        popularity_count=0,
        popularity_rank=None,
        sources=("rapfi_candidate",),
        black_reply="j9",
        black_eval="42",
        forced_mate_distance=None,
    )
    filtered = WhiteSurpriseFilter(
        prefix=prefix,
        reply="i9",
        white_eval=-1_000_000,
        top_eval=-100,
        eval_gap=999_900,
        risk="two_step_forced_loss",
        risk_eval=None,
        surprise_score=100,
        complexity_score=10,
        final_score=-1_000_000,
    )
    output = tmp_path / "white_surprise_book_pending.jsonl"

    written_count = write_white_surprise_pending(output, [candidate], filters=[filtered])

    assert written_count == 0
    assert output.read_text(encoding="utf-8") == ""
