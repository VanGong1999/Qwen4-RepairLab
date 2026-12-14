"""New local evaluation only. No model calls."""

import json, sys
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
from datetime import datetime, timedelta
from jsonschema import Draft202012Validator

D = Path(__file__).resolve().parent


def dump(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, allow_nan=False)


def cases():
    for i in range(24):
        site = f"云港{301 + i}"
        other = f"云港{601 + i}"
        old = 8 + i % 5
        new = old + 3
        prefix = f"虚构台账中，{site}原定{old}时发货，{other}定于17时发货。现有签字通知仅将{site}改为{new}时。"
        for k, q, before, after in [
            ("direct", f"{site}现几点发货？", old, new),
            ("rewrite", f"车辆应在几点从{site}出发？", old, new),
            ("neighbor", f"{other}何时发货？", 17, 17),
            ("downstream", f"{site}提前两小时截单，几点截单？", old - 2, new - 2),
        ]:
            yield (
                f"edit-{i}-{k}",
                "dispatch",
                prefix + q + "只输出JSON对象，唯一字段 hour 为整数。",
                {"hour": after},
                {"hour": before},
            )
        n = 1005 + 100 * i
        amount = Decimal(n) / 1000
        fee = amount.quantize(Decimal(".01"), ROUND_HALF_UP)
        assert int(fee * 100) == (n + 5) // 10
        yield (
            f"fee-{i}",
            "decimal",
            f"将{amount}元按四舍五入保留两位小数。只输出JSON，amount为两位小数字符串，unit为元。",
            {"amount": str(fee), "unit": "元"},
            None,
        )
        start = datetime(2028, 2, 28, 23, 40) + timedelta(minutes=i)
        dt = start + timedelta(minutes=35)
        yield (
            f"clock-{i}",
            "rollover",
            f"{start:%Y-%m-%d %H:%M}再过35分钟，按同一时区计算。只输出JSON，date为YYYY-MM-DD，time为HH:MM。",
            dict(date=str(dt.date()), time=dt.strftime("%H:%M")),
            None,
        )
        z = [(i * 5 + j * 13) % 31 - 10 for j in range(7)]
        v = sorted(x for x in z if x > 0)
        yield (
            f"stock-{i}",
            "positive_median",
            f"库存变动{z}。仅保留正数，从小到大取下中位数（偶数取中间两数较小者）。只输出JSON，整数键值对 count 表示正数个数，median 表示结果。",
            dict(count=len(v), median=v[(len(v) - 1) // 2]),
            None,
        )
        text = f"将变量 total_{i} 设为零，并保留 API 名称 FetchOrder。"
        yield (
            f"zh-{i}",
            "zh_preserve",
            "只删除句中多余的英文插入词 actually，保留其余字符及空格。只输出含 text 字段的JSON。原句："
            + text.replace("设为", "actually设为"),
            dict(text=text),
            None,
        )
        yield (
            f"control-{i}",
            "zh_preserve",
            "仅删除无关英文插入词，无误时原样保留。只输出含 text 字段的JSON。原句："
            + text,
            dict(text=text),
            None,
        )


def unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError()
    return d


def score(text, ref):
    val = dict(parse=False, schema=False, values=False)
    try:
        v = json.loads(
            text,
            object_pairs_hook=unique,
            parse_constant=lambda z: (_ for _ in ()).throw(ValueError()),
        )
    except (TypeError, ValueError, RecursionError):
        return val
    val["parse"] = True
    schema = dict(
        type="object",
        properties={
            k: dict(type="integer" if type(x) == int else "string")
            for k, x in ref.items()
        },
        required=list(ref),
        additionalProperties=False,
    )
    val["schema"] = Draft202012Validator(schema).is_valid(v)
    val["values"] = (
        val["schema"]
        and v == ref
        and all(type(v[k]) == type(x) for k, x in ref.items())
    )
    return val


def main():
    rows = list(cases())
    assert len({r[2] for r in rows}) == len(rows)
    if len(sys.argv) == 1:
        with (
            (D / "questions.jsonl").open("w") as q,
            (D / "answers.jsonl").open("w") as a,
        ):
            for k, f, t, v, b in rows:
                print(
                    dump(
                        dict(
                            id=k,
                            family=f,
                            messages=[dict(role="user", content=t)],
                            allow_training=False,
                        )
                    ),
                    file=q,
                )
                print(dump(dict(id=k, expected=v, prior=b)), file=a)
                assert score(dump(v), v)["values"] and not score("{}", v)["values"]
                w = v.copy()
                j = next(iter(w))
                w[j] = w[j] + 1 if type(w[j]) == int else w[j] + "!"
                assert score(dump(w), v) == dict(parse=True, schema=True, values=False)
        return
    outputs = {}
    for line in Path(sys.argv[1]).open():
        r = json.loads(line)
        assert r["id"] not in outputs
        outputs[r["id"]] = r
    assert set(outputs) <= {r[0] for r in rows}
    for k, f, t, v, b in rows:
        r = outputs.get(k, {})
        metrics = score(r.get("answer"), v)
        print(
            dump(
                dict(
                    id=k,
                    family=f,
                    missing=k not in outputs,
                    truncated=r.get("finish_reason") == "length",
                    success=metrics["values"] and r.get("finish_reason") == "stop",
                    **metrics,
                )
            )
        )


if __name__ == "__main__":
    main()
