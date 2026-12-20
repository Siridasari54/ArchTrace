"""Tests for the inventory service."""

from inventory.models import Item
from inventory.service import InventoryService


def test_add_and_get_item() -> None:
    service = InventoryService()
    service.add_item(Item(sku="X1", name="Bolt", quantity=5))
    assert service.get_item("X1").name == "Bolt"


def test_remove_item() -> None:
    service = InventoryService()
    service.add_item(Item(sku="X1", name="Bolt", quantity=5))
    assert service.remove_item("X1") is True
    assert service.remove_item("X1") is False


def test_find_low_stock() -> None:
    service = InventoryService()
    service.add_item(Item(sku="X1", name="Bolt", quantity=2))
    service.add_item(Item(sku="X2", name="Nut", quantity=50))
    low = service.find_low_stock(10)
    assert [i.sku for i in low] == ["X1"]
