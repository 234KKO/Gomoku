import json
from pathlib import Path

import numpy as np

from wuziqi_detector.game_logic import BLACK, WHITE
from wuziqi_detector.opening_book import (
    AntiBookEntry,
    BookEntry,
    OpeningBook,
    code_to_move,
    history_to_sequence,
    load_anti_book_entries,
    load_book_entries,
    load_counter_book_entries,
    move_to_code,
    sequence_to_moves,
)


def test_move_code_round_trips_gomocalc_style_coordinates():
    assert move_to_code((7, 7)) == "h8"
    assert move_to_code((0, 0)) == "a15"
    assert move_to_code((14, 14)) == "o1"
    assert code_to_move("H8") == (7, 7)
    assert code_to_move("o1") == (14, 14)


def test_history_to_sequence_ignores_stone_colors_for_storage_key():
    history = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (5, 6, BLACK),
    ]

    assert history_to_sequence(history) == "h8g9g10"


def test_load_book_entries_reads_jsonl_and_direct_lookup(tmp_path):
    book_path = tmp_path / "main_book.jsonl"
    book_path.write_text(
        json.dumps(
            {
                "sequence": "h8g9g10",
                "next": "h10",
                "color": "white",
                "weight": 120,
                "source": "test",
                "verified": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    entries = load_book_entries(book_path)
    book = OpeningBook(entries=entries)
    history = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (5, 6, BLACK),
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    assert len(entries) == 1
    assert book.find_move(board, WHITE, history) == (5, 7)


def test_opening_book_builds_trie_node_with_metadata_fields(tmp_path):
    book_path = tmp_path / "main_book.jsonl"
    book_path.write_text(
        json.dumps(
            {
                "sequence": "h8",
                "next": "i9",
                "color": "white",
                "weight": 120,
                "source": "test_source",
                "verified": True,
                "visit_count": 9,
                "win_count": 4,
                "loss_count": 2,
                "poison_score": 3,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    book = OpeningBook(entries=load_book_entries(book_path))
    node = book.root.children[code_to_move("h8")]

    assert node.move == code_to_move("h8")
    assert node.weight == 120
    assert node.source == "test_source"
    assert node.visit_count == 9
    assert node.win_count == 4
    assert node.loss_count == 2
    assert node.poison_score == 3
    assert node.verified is True
    assert node.best_reply == code_to_move("i9")


def test_opening_book_trie_node_keeps_multiple_branch_entries(tmp_path):
    book_path = tmp_path / "main_book.jsonl"
    rows = [
        {
            "sequence": "h8",
            "next": "g9",
            "color": "white",
            "weight": 50,
            "source": "low",
            "verified": True,
        },
        {
            "sequence": "h8",
            "next": "i9",
            "color": "white",
            "weight": 100,
            "source": "high",
            "verified": True,
        },
    ]
    book_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    book = OpeningBook(entries=load_book_entries(book_path))
    node = book.root.children[code_to_move("h8")]

    assert len(node.entries) == 2
    assert {stored.entry.source for stored in node.entries} == {"low", "high"}
    assert node.best_reply == code_to_move("i9")


def test_opening_book_chooses_highest_weight_verified_entry(tmp_path):
    book_path = tmp_path / "main_book.jsonl"
    rows = [
        {"sequence": "h8", "next": "g9", "color": "white", "weight": 10, "source": "low", "verified": True},
        {"sequence": "h8", "next": "i9", "color": "white", "weight": 30, "source": "high", "verified": True},
        {"sequence": "h8", "next": "j9", "color": "white", "weight": 90, "source": "unverified", "verified": False},
    ]
    book_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    book = OpeningBook(entries=load_book_entries(book_path))
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK

    assert book.find_move(board, WHITE, [(7, 7, BLACK)]) == (6, 8)


def test_opening_book_matches_symmetric_position_and_returns_real_board_move(tmp_path):
    book_path = tmp_path / "main_book.jsonl"
    book_path.write_text(
        json.dumps(
            {
                "sequence": "h8g9i9",
                "next": "j9",
                "color": "white",
                "weight": 100,
                "source": "test",
                "verified": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    book = OpeningBook(entries=load_book_entries(book_path))
    mirrored_history = [
        (7, 7, BLACK),
        (6, 8, WHITE),
        (6, 6, BLACK),
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in mirrored_history:
        board[row, col] = stone

    assert book.find_move(board, WHITE, mirrored_history) == (6, 5)


def test_anti_book_blocks_bad_move_and_falls_back_to_safe_candidate(tmp_path):
    main_path = tmp_path / "main_book.jsonl"
    anti_path = tmp_path / "anti_book.jsonl"
    main_rows = [
        {"sequence": "h8", "next": "i9", "color": "white", "weight": 100, "source": "high", "verified": True},
        {"sequence": "h8", "next": "g9", "color": "white", "weight": 50, "source": "safe", "verified": True},
    ]
    anti_rows = [
        {
            "prefix": "h8",
            "bad_move": "i9",
            "reason": "black_forced_mate",
            "black_eval": "+M13",
            "source": "test",
        }
    ]
    main_path.write_text("\n".join(json.dumps(row) for row in main_rows) + "\n", encoding="utf-8")
    anti_path.write_text("\n".join(json.dumps(row) for row in anti_rows) + "\n", encoding="utf-8")
    book = OpeningBook(
        entries=load_book_entries(main_path),
        anti_entries=load_anti_book_entries(anti_path),
    )
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK

    assert book.find_move(board, WHITE, [(7, 7, BLACK)]) == (6, 6)


def test_opening_book_prefers_exact_entry_before_symmetric_equivalent(tmp_path):
    book_path = tmp_path / "main_book.jsonl"
    rows = [
        {"sequence": "h8g9g10", "next": "h10", "color": "white", "weight": 100, "source": "manual", "verified": True},
        {"sequence": "h8g9f9", "next": "g8", "color": "white", "weight": 100, "source": "manual", "verified": True},
    ]
    book_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    book = OpeningBook(entries=load_book_entries(book_path))
    history = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    assert book.find_move(board, WHITE, history) == (7, 6)


def test_counter_book_entries_use_prefix_reply_format_and_override_main_book(tmp_path):
    main_path = tmp_path / "main_book.jsonl"
    counter_path = tmp_path / "counter_book.jsonl"
    main_path.write_text(
        json.dumps(
            {
                "sequence": "h8",
                "next": "g9",
                "color": "white",
                "weight": 100,
                "source": "main",
                "verified": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    counter_path.write_text(
        json.dumps(
            {
                "prefix": "h8",
                "reply": "i9",
                "color": "white",
                "source": "loss_review",
                "verified": True,
                "black_eval": "42",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    book = OpeningBook(
        entries=[
            *load_book_entries(main_path),
            *load_counter_book_entries(counter_path),
        ]
    )
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK

    assert book.find_move(board, WHITE, [(7, 7, BLACK)]) == (6, 8)


def test_verified_counter_book_contains_unknown_opening_reply():
    entries = load_counter_book_entries(Path("data/books/counter_book.jsonl"))
    book = OpeningBook(entries=entries)
    moves = [code_to_move(code) for code in ["h8", "h9", "h6", "i10", "i8"]]
    history = [
        (row, col, BLACK if index % 2 == 0 else WHITE)
        for index, (row, col) in enumerate(moves)
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    assert book.find_move(board, WHITE, history) == code_to_move("g8")


def test_real_anti_book_blocks_poisoned_white2_reply():
    book = OpeningBook(
        entries=[
            *load_book_entries(Path("data/books/main_book.jsonl")),
            *load_counter_book_entries(Path("data/books/counter_book.jsonl")),
        ],
        anti_entries=load_anti_book_entries(Path("data/books/anti_book.jsonl")),
    )
    history = [(7, 7, BLACK)]
    board = np.zeros((15, 15), dtype=np.uint8)
    board[7, 7] = BLACK

    assert book.find_move(board, WHITE, history) is None


def test_real_anti_book_preserves_verified_counter_branch_after_other_white2():
    book = OpeningBook(
        entries=[
            *load_book_entries(Path("data/books/main_book.jsonl")),
            *load_counter_book_entries(Path("data/books/counter_book.jsonl")),
        ],
        anti_entries=load_anti_book_entries(Path("data/books/anti_book.jsonl")),
    )
    moves = [code_to_move(code) for code in ["h8", "i9", "h6", "i10", "h7"]]
    history = [
        (row, col, BLACK if index % 2 == 0 else WHITE)
        for index, (row, col) in enumerate(moves)
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    assert book.find_move(board, WHITE, history) == code_to_move("h9")


def test_anti_book_blocks_descendants_after_poisoned_move(tmp_path):
    main_path = tmp_path / "main_book.jsonl"
    anti_path = tmp_path / "anti_book.jsonl"
    main_rows = [
        {"sequence": "h8g9g10", "next": "h10", "color": "white", "weight": 100, "source": "test", "verified": True},
    ]
    anti_rows = [
        {
            "prefix": "h8",
            "bad_move": "g9",
            "reason": "black_forced_mate",
            "black_eval": "+M13",
            "source": "test",
        }
    ]
    main_path.write_text("\n".join(json.dumps(row) for row in main_rows) + "\n", encoding="utf-8")
    anti_path.write_text("\n".join(json.dumps(row) for row in anti_rows) + "\n", encoding="utf-8")
    book = OpeningBook(
        entries=load_book_entries(main_path),
        anti_entries=load_anti_book_entries(anti_path),
    )
    history = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (5, 6, BLACK),
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    assert book.find_move(board, WHITE, history) is None


def test_anti_book_blocks_symmetric_descendants_after_poisoned_move():
    book = OpeningBook(
        entries=[
            BookEntry(
                sequence="h8g9g10h10f8",
                next="g8",
                color=WHITE,
                weight=100,
                source="test",
                verified=True,
            )
        ],
        anti_entries=[
            AntiBookEntry(
                prefix="h8g9g10",
                bad_move="h10",
                reason="black_forced_mate",
                black_eval="+M13",
                source="test",
            )
        ],
    )
    history = [
        (7, 7, BLACK),
        (6, 8, WHITE),
        (5, 8, BLACK),
        (5, 7, WHITE),
        (7, 9, BLACK),
    ]
    board = np.zeros((15, 15), dtype=np.uint8)
    for row, col, stone in history:
        board[row, col] = stone

    assert book.find_move(board, WHITE, history) is None


def test_real_anti_book_blocks_recent_white_surprise_avoid_moves():
    avoid_moves = [
        ("h8i9g7h9g10", "g8"),
        ("h8i9j6h9j8", "i7"),
        ("h8i9j6h9j8", "j7"),
        ("h8i9g7g9h9", "i8"),
        ("h8i9j9j8i7", "i8"),
        ("h8i9j8i8h9", "g9"),
        ("h8h9j10i9j8", "j11"),
        ("h8i9j9j8i8", "i7"),
        ("h8i9j10h9i8", "i7"),
        ("h8i9j10h9j8", "j7"),
        ("h8i9j10h9i11", "g9"),
        ("h8i9j10h9i11", "h12"),
        ("h8i9j10i7i8", "h9"),
        ("h8i9j9i8j8", "h9"),
        ("h8i9j10h11i8", "j8"),
        ("h8i9j10h11i11", "j8"),
        ("h8i9j10i7k9", "l8"),
        ("h8i9j10h11i11", "h10"),
        ("h8i9j9j8k7", "i8"),
        ("h8i9j10h11j9", "i11"),
        ("h8i9j9j8k7", "j7"),
        ("h8i9j10h11j9", "i8"),
        ("h8i9j10h11j9", "j11"),
        ("h8i9j8h7i10", "i7"),
        ("h8i9j8i8i10", "h10"),
        ("h8i9j8h7i10", "i8"),
        ("h8i9i8j8j9", "h6"),
        ("h8i9i8g8g10", "h10"),
        ("h8i9i7g9h7", "g8"),
        ("h8i9i8h9g7", "g9"),
        ("h8i9i7g9h7", "f8"),
        ("h8i9i8g8j7", "j8"),
        ("h8i9g7h9i8", "i7"),
        ("h8i9g7h9j9", "h6"),
        ("h8i9j10h10g11", "h11"),
        ("h8i9j10h10k7", "j8"),
        ("h8i9j10h10k7", "i11"),
    ]
    anti_entries = load_anti_book_entries(Path("data/books/anti_book.jsonl"))

    for prefix, bad_move in avoid_moves:
        moves = sequence_to_moves(prefix)
        history = [
            (row, col, BLACK if index % 2 == 0 else WHITE)
            for index, (row, col) in enumerate(moves)
        ]
        board = np.zeros((15, 15), dtype=np.uint8)
        for row, col, stone in history:
            board[row, col] = stone
        book = OpeningBook(
            entries=[
                BookEntry(
                    sequence=prefix,
                    next=bad_move,
                    color=WHITE,
                    weight=999,
                    source="recent_avoid_regression",
                    verified=True,
                )
            ],
            anti_entries=anti_entries,
        )

        assert book.find_move(board, WHITE, history) is None
