import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from checkout import Detection, build_receipt, load_menu  # noqa: E402

MENU = {"plov": 8.9, "bread": 1.2, "tea": 1.2}


def test_groups_items_and_totals():
    dets = [Detection("plov", 0.9), Detection("bread", 0.8), Detection("bread", 0.7)]
    receipt = build_receipt(dets, MENU, per_piece=True)
    assert [(l.item, l.quantity, l.subtotal) for l in receipt.lines] == [("bread", 2, 2.4), ("plov", 1, 8.9)]
    assert receipt.total == 11.3
    assert not receipt.needs_review


def test_uncertain_item_is_flagged():
    receipt = build_receipt([Detection("tea", 0.42)], MENU, review_below=0.5)
    assert receipt.lines[0].needs_review
    assert receipt.needs_review


def test_unknown_item_is_not_charged():
    receipt = build_receipt([Detection("plov", 0.9), Detection("caviar", 0.9)], MENU)
    assert receipt.total == 8.9
    assert receipt.unpriced == ["caviar"]
    assert receipt.needs_review


def test_empty_tray():
    receipt = build_receipt([], MENU)
    assert receipt.lines == [] and receipt.total == 0


def test_menu_covers_all_241_classes():
    menu = load_menu()
    assert len(menu) == 241
    assert all(price >= 0 for price in menu.values())


def test_per_portion_bills_each_item_once():
    dets = [Detection("bread", 0.8)] * 5 + [Detection("plov", 0.9)]
    receipt = build_receipt(dets, MENU)
    assert [(l.item, l.quantity, l.pieces) for l in receipt.lines] == [("bread", 1, 5), ("plov", 1, 1)]
    assert receipt.total == 10.1


def test_per_piece_bills_every_detection():
    dets = [Detection("bread", 0.8)] * 5 + [Detection("plov", 0.9)]
    receipt = build_receipt(dets, MENU, per_piece=True)
    assert [(l.item, l.quantity, l.pieces) for l in receipt.lines] == [("bread", 5, 5), ("plov", 1, 1)]
    assert receipt.total == 14.9


def test_review_uses_lowest_confidence_in_both_modes():
    dets = [Detection("tea", 0.9), Detection("tea", 0.4)]
    for per_piece in (False, True):
        line = build_receipt(dets, MENU, per_piece=per_piece).lines[0]
        assert line.lowest_confidence == 0.4 and line.needs_review
