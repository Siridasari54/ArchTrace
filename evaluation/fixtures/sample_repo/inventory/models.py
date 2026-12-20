"""Data models for the inventory CLI."""

from dataclasses import dataclass


@dataclass
class Item:
    """A single inventory item with stock and pricing information."""

    sku: str
    name: str
    quantity: int
    price: float = 0.0
