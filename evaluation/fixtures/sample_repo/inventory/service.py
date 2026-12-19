"""Core inventory business logic."""

from inventory.models import Item


class InventoryService:
    """Manages a collection of inventory items in memory."""

    def __init__(self) -> None:
        self._items: dict[str, Item] = {}

    def add_item(self, item: Item) -> None:
        """Add or replace an item keyed by its SKU."""
        self._items[item.sku] = item

    def remove_item(self, sku: str) -> bool:
        """Remove an item by SKU; returns True if it existed."""
        return self._items.pop(sku, None) is not None

    def get_item(self, sku: str) -> Item | None:
        """Return the item for a SKU, or None if missing."""
        return self._items.get(sku)

    def list_items(self) -> list[Item]:
        """Return all items sorted by name."""
        return sorted(self._items.values(), key=lambda i: i.name)

    def find_low_stock(self, threshold: int) -> list[Item]:
        """Return items whose quantity is below the threshold."""
        return [i for i in self._items.values() if i.quantity < threshold]

    def total_value(self) -> float:
        """Return the total value of all stock (quantity * price)."""
        return sum(i.quantity * i.price for i in self._items.values())
