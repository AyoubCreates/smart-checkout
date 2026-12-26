"""Turn food detections into a checkout receipt.

Kept separate from the user interface so it can be tested without a model or a GPU.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

MENU_FILE = Path(__file__).with_name("menu_prices.csv")


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float


@dataclass(frozen=True)
class ReceiptLine:
    item: str
    quantity: int
    pieces: int
    unit_price: float
    subtotal: float
    lowest_confidence: float
    needs_review: bool


@dataclass(frozen=True)
class Receipt:
    lines: list[ReceiptLine]
    total: float
    unpriced: list[str]

    @property
    def needs_review(self) -> bool:
        return bool(self.unpriced) or any(line.needs_review for line in self.lines)


def load_menu(path: Path = MENU_FILE) -> dict[str, float]:
    with open(path, newline="", encoding="utf-8") as f:
        return {row["class"]: float(row["price_eur"]) for row in csv.DictReader(f)}


def build_receipt(
    detections: list[Detection],
    menu: dict[str, float],
    review_below: float = 0.5,
    per_piece: bool = False,
) -> Receipt:
    """Group detections by item and price them.

    By default each item is billed once per tray ("per portion"): five cherry tomatoes
    or two strips of bacon on one plate are one portion, not five or two. The number of
    detected pieces is still reported. With `per_piece=True` every detection is billed,
    for items sold by the piece (bottles, bread rolls). The known limit of the default:
    two real portions of the same dish on one tray are billed once.

    An item is flagged for staff review when any of its detections is below
    `review_below`, the way a real self-checkout asks before charging an unsure item.
    Items missing from the menu are listed separately and never charged.
    """
    grouped: dict[str, list[float]] = defaultdict(list)
    unpriced: set[str] = set()
    for det in detections:
        if det.label in menu:
            grouped[det.label].append(det.confidence)
        else:
            unpriced.add(det.label)

    lines = []
    for item, confidences in sorted(grouped.items()):
        pieces = len(confidences)
        quantity = pieces if per_piece else 1
        unit_price = menu[item]
        lowest = min(confidences)
        lines.append(
            ReceiptLine(
                item=item,
                quantity=quantity,
                pieces=pieces,
                unit_price=unit_price,
                subtotal=round(quantity * unit_price, 2),
                lowest_confidence=round(lowest, 2),
                needs_review=lowest < review_below,
            )
        )
    total = round(sum(line.subtotal for line in lines), 2)
    return Receipt(lines=lines, total=total, unpriced=sorted(unpriced))
