"""A bounded, causal key-value memory with one candidate per bank."""

from array import array
from collections.abc import Iterator
from operator import index

_MASK64 = (1 << 64) - 1
_MAX_ID = (1 << 63) - 1
_BANK_SALT = 0x9E3779B97F4A7C15
_EMPTY = -1


def _mix64(number: int) -> int:
    # SplitMix64 finalizer. The bank salt changes the input to each bank.
    number = ((number ^ (number >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    number = ((number ^ (number >> 27)) * 0x94D049BB133111EB) & _MASK64
    return number ^ (number >> 31)


class ReflexMemory:
    """Store nonnegative int64 keys and values for a single stream.

    A read checks candidate tags and returns None on a miss.
    A write updates an existing key, uses an empty candidate, or evicts the
    candidate with the oldest write. Reads never refresh the eviction order.
    """

    def __init__(self, banks: int, slots_per_bank: int):
        if banks < 1 or slots_per_bank < 1:
            raise ValueError("banks and slots_per_bank must be positive")
        self._slots_per_bank = slots_per_bank
        self._bank_offsets = tuple(
            (bank * slots_per_bank, (bank + 1) * _BANK_SALT & _MASK64)
            for bank in range(banks)
        )
        capacity = banks * slots_per_bank
        self._keys = array("q", [_EMPTY]) * capacity
        self._values = array("q", [0]) * capacity
        self._written_at = array("q", [_EMPTY]) * capacity
        self._clock = 0
        self._evictions = 0

    @property
    def evictions(self) -> int:
        return self._evictions

    @property
    def state_bytes(self) -> int:
        """Packed slot storage, excluding Python object metadata."""
        return len(self._keys) * self._keys.itemsize * 3

    def _candidates(self, key: int) -> Iterator[int]:
        for offset, salt in self._bank_offsets:
            row = _mix64((key + salt) & _MASK64) % self._slots_per_bank
            yield offset + row

    def read(self, key: int) -> int | None:
        key = index(key)
        if not 0 <= key <= _MAX_ID:
            raise ValueError("key must be a nonnegative int64")
        for slot in self._candidates(key):
            if self._keys[slot] == key:
                return self._values[slot]
        return None

    def write(self, key: int, value: int) -> None:
        key, value = index(key), index(value)
        if not 0 <= key <= _MAX_ID or not 0 <= value <= _MAX_ID:
            raise ValueError("key and value must be nonnegative int64s")

        victim = _EMPTY
        for slot in self._candidates(key):
            if self._keys[slot] == key:
                victim = slot
                break
            if victim == _EMPTY or self._written_at[slot] < self._written_at[victim]:
                victim = slot

        old_key = self._keys[victim]
        if old_key != _EMPTY and old_key != key:
            self._evictions += 1
        self._keys[victim] = key
        self._values[victim] = value
        self._written_at[victim] = self._clock
        self._clock += 1
