import numpy as np

from wuziqi_detector.adapters.book_repository import BookRepository
from wuziqi_detector.game_logic import BLACK


class FakeBook:
    def __init__(self):
        self.move = (7, 7)
        self.blocked = False

    def choose(self, board, own_color, move_history):
        return self.move

    def is_anti_move(self, move_history, move):
        return self.blocked


def test_book_repository_finds_opening_move():
    repo = BookRepository(book_factory=FakeBook)

    move = repo.find_move(np.zeros((15, 15), dtype=np.uint8), BLACK, ())

    assert move == (7, 7)


def test_book_repository_checks_anti_book():
    repo = BookRepository(book_factory=FakeBook)
    repo._book.blocked = True

    assert repo.blocks((), (7, 7)) is True
