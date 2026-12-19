"""Text report generation for inventory data."""

from inventory.models import Item
from inventory.service import InventoryService


def generate_report(service: InventoryService) -> str:
    """Build a plain-text summary report of the inventory."""
    items = service.list_items()
    lines = [f"Inventory Report — {len(items)} item(s)", ""]
    for item in items:
        lines.append(
            f"- {item.name} ({item.sku}): qty={item.quantity}, ${item.price:.2f}"
        )
    lines.append("")
    lines.append(f"Total value: ${service.total_value():.2f}")
    return "\n".join(lines)
