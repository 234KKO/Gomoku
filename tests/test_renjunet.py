import gzip

from wuziqi_detector.game_logic import BLACK, WHITE
from wuziqi_detector.renjunet import (
    RenjuNetGame,
    download_renjunet_database,
    iter_renjunet_games,
    opening_candidates_from_games,
    renjunet_move_text_to_history,
)


def test_renjunet_move_text_to_history_uses_same_orientation_as_gomocalc():
    history = renjunet_move_text_to_history("h8 g9 f9 g8")

    assert history == [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
        (7, 6, WHITE),
    ]


def test_iter_renjunet_games_reads_plain_xml_games_stream(tmp_path):
    xml_path = tmp_path / "renjunet.xml"
    xml_path.write_text(
        """<?xml version="1.0"?>
<database version="1.0" date="2026-06-04">
  <games>
    <game id="1" rule="0" bresult="1">
      <move>h8 g9 f9 g8</move>
    </game>
    <game id="2" rule="1" bresult="0">
      <move>h8 g9 f9 i9</move>
    </game>
  </games>
</database>
""",
        encoding="utf-8",
    )

    games = list(iter_renjunet_games(xml_path))

    assert games == [
        RenjuNetGame(
            id="1",
            attrs={"id": "1", "rule": "0", "bresult": "1"},
            move_text="h8 g9 f9 g8",
            history=[
                (7, 7, BLACK),
                (6, 6, WHITE),
                (6, 5, BLACK),
                (7, 6, WHITE),
            ],
        ),
        RenjuNetGame(
            id="2",
            attrs={"id": "2", "rule": "1", "bresult": "0"},
            move_text="h8 g9 f9 i9",
            history=[
                (7, 7, BLACK),
                (6, 6, WHITE),
                (6, 5, BLACK),
                (6, 8, WHITE),
            ],
        ),
    ]


def test_iter_renjunet_games_reads_gzip_xml(tmp_path):
    gz_path = tmp_path / "renjunet.xml.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as file:
        file.write(
            """<database><games><game id="7"><move>h8 g9 f9 g8</move></game></games></database>"""
        )

    games = list(iter_renjunet_games(gz_path))

    assert len(games) == 1
    assert games[0].id == "7"
    assert games[0].history[-1] == (7, 6, WHITE)


def test_opening_candidates_from_games_counts_next_move_after_prefix():
    prefix = [
        (7, 7, BLACK),
        (6, 6, WHITE),
        (6, 5, BLACK),
    ]
    games = [
        RenjuNetGame("1", {}, "", [*prefix, (7, 6, WHITE), (8, 6, BLACK)]),
        RenjuNetGame("2", {}, "", [*prefix, (7, 6, WHITE), (8, 5, BLACK)]),
        RenjuNetGame("3", {}, "", [*prefix, (6, 8, WHITE), (7, 8, BLACK)]),
        RenjuNetGame("4", {}, "", [(7, 7, BLACK), (6, 6, WHITE), (5, 6, BLACK)]),
    ]

    candidates = opening_candidates_from_games(games, prefix, min_count=1)

    assert candidates == [((7, 6), 2), ((6, 8), 1)]


def test_download_renjunet_database_writes_response_bytes(tmp_path, monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def read(self):
            return b"renjunet-bytes"

    calls = []

    def fake_urlopen(url, timeout):
        calls.append((url, timeout))
        return FakeResponse()

    monkeypatch.setattr("wuziqi_detector.renjunet.urlopen", fake_urlopen)

    target = tmp_path / "data" / "renjunet.xml.gz"
    result = download_renjunet_database(target, timeout=12)

    assert result == target
    assert target.read_bytes() == b"renjunet-bytes"
    assert calls == [("https://gomoku.renju.net/game/download/", 12)]
