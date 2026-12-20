"""Command-line entry point for the inventory tool."""

import sys

from inventory.models import Item
from inventory.report import generate_report
from inventory.service import InventoryService


def main(argv: list[str] | None = None) -> int:
    """Seed a small inventory and print a text report."""
    args = argv if argv is not None else sys.argv[1:]
    service = InventoryService()
    service.add_item(Item(sku="A1", name="Widget", quantity=10, price=2.5))
    service.add_item(Item(sku="B2", name="Gadget", quantity=3, price=9.0))
    print(generate_report(service))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
