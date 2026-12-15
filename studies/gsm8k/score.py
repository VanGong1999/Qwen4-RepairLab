"""Score saved GSM8K final answers without executing model text."""

import re
from fractions import Fraction


def number(text):
    text = text.strip().replace(",", "")
    if text.startswith("$"):
        text = text[1:]
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text):
        raise ValueError("not one decimal number")
    return Fraction(text)


def extract(text):
    found = []
    pattern = r"(?im)^\s*(?:Final\s+answer|Answer|####|最终答案|答案)\s*[:：]?\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)"
    for match in re.finditer(pattern, text):
        tail = text[match.end() :].splitlines()[0] if text[match.end() :] else ""
        if re.search(r"\d|\bor\b", tail, re.I):
            continue
        try:
            found.append((match.start(), number(match[1]), "explicit_marker"))
        except ValueError:
            pass
    if found:
        return max(found, key=lambda x: x[0])[1:]
    for match in re.finditer(r"\\boxed\{\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*\}", text):
        try:
            found.append((match.start(), number(match[1]), "boxed"))
        except ValueError:
            pass
    if found:
        return max(found, key=lambda x: x[0])[1:]
    try:
        return number(text), "plain_number"
    except ValueError:
        return None, "unparsed"


def grade(response, expected, finish):
    value, method = extract(response)
    return dict(
        parsed_numeric=None if value is None else str(value),
        parse_method=method,
        correct=finish == "stop" and value == number(expected),
        matched_even_if_truncated=value == number(expected),
    )
