"""Offline integer calculator. Accepts only a flat JSON array and six known operations."""

import json


def execute(text):
    if not isinstance(text, str) or len(text) > 600:
        raise ValueError("invalid length")
    r = json.loads(text)
    if type(r) != list or not 3 <= len(r) <= 32 or type(r[0]) != str:
        raise ValueError("invalid array")
    op, *v = r
    if any(type(i) != int or abs(i) > 100000 for i in v):
        raise ValueError("integer arguments required")
    if op == "stock":
        start, boxes, size, sent = v
        return dict(incoming=boxes * size, answer=start + boxes * size - sent)
    if op == "change":
        paid, price, qty, price2, qty2 = v
        cost = price * qty + price2 * qty2
        return dict(cost=cost, answer=paid - cost)
    if op == "tally":
        threshold, *values = v
        kept = [i for i in values if i >= threshold]
        return dict(count=len(kept), answer=sum(kept))
    if op == "batches":
        capacity, start, boxes, size = v
        if capacity <= 0:
            raise ValueError("capacity")
        n = start + boxes * size
        return dict(total=n, answer=(n + capacity - 1) // capacity)
    if op == "priority":
        if len(v) % 2:
            raise ValueError("unpaired updates")
        final = dict(zip(v[::2], v[1::2]))
        return dict(count=len(final), answer=sum(final.values()))
    if op == "billing":
        qty, unit_mills = v
        if min(v) < 0:
            raise ValueError("negative bill")
        return dict(mills=qty * unit_mills, answer=(qty * unit_mills + 5) // 10)
    raise ValueError("unknown operation")
