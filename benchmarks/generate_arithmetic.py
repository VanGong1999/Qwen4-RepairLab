"""Generate the arithmetic portion of StructTrace CalcLab. Standard library only."""

from random import Random
from decimal import Decimal, ROUND_HALF_UP
from math import ceil
import json, hashlib, re


def generate():
    rng = Random(73519)
    seen = set()
    for domain in ["stock", "change", "tally", "batches", "priority", "billing"]:
        for index in range(544):
            split = "train" if index < 512 else "validation" if index < 528 else "test"
            test = split == "test"
            while True:
                a = rng.randint(11, 69)
                b = rng.randint(2, 12)
                c = rng.randint(3, 22)
                d = rng.randint(1, 8)
                if domain == "stock":
                    u = a + b * c
                    v = rng.randint(2, u - 1)
                    text = (
                        f"仓库初存{a}件，又收到{b}箱，每箱{c}件，随后发出{v}件。"
                        if not test
                        else f"柜台在发走{v}份之前有两批货，原有{a}份，补进每包{c}份的货共{b}包。"
                    )
                    obj = dict(incoming=b * c, answer=u - v)
                    fields = "incoming 为新收数量，answer 为最终库存"
                    assert obj["answer"] == a + sum([c] * b) - v
                elif domain == "change":
                    price = a * b + c * d
                    paid = (price // 50 + 1) * 50
                    text = (
                        f"买{b}本书，每本{a}元，另买{d}支笔，每支{c}元，付款{paid}元。"
                        if not test
                        else f"交给店员{paid}元，买了单价{c}元的点心{d}件和单价{a}元的礼盒{b}份。"
                    )
                    fields = "cost 为总价，answer 为找零金额"
                    obj = dict(cost=price, answer=paid - price)
                    assert sum([a] * b + [c] * d) + obj["answer"] == paid
                elif domain == "tally":
                    arr = [rng.randrange(-8, 19) for _ in range(rng.randint(5, 9))]
                    arr[rng.randrange(len(arr))] = b
                    text = (
                        f"列表 {arr} 中每个不小于 {b} 的数都入选。"
                        if not test
                        else f"分数低于 {b} 的全部剔除，原始分数为 {arr}。"
                    )
                    fields = "count 为入选个数，answer 为入选总和，重复值分别计数"
                    vals = [x for x in arr if x >= b]
                    obj = dict(count=len(vals), answer=sum(vals))
                    assert obj["answer"] == sum(arr) - sum(
                        x for x in arr if x < b
                    ) and obj["count"] == len(arr) - sum(x < b for x in arr)
                elif domain == "batches":
                    n = a + b * c
                    text = (
                        f"原有{a}张卡片，再领到{b}捆，每捆{c}张。每个袋子最多装{d + 2}张。"
                        if not test
                        else f"每车可载{d + 2}箱。散放的{a}箱和{c}排货物都要运走，每排有{b}箱。"
                    )
                    fields = "total 为总件数，answer 为至少需要的" + (
                        "车次" if test else "袋数"
                    )
                    obj = dict(total=n, answer=ceil(n / (d + 2)))
                    assert (
                        (obj["answer"] - 1) * (d + 2)
                        < a + sum([b] * c)
                        <= obj["answer"] * (d + 2)
                    )
                elif domain == "priority":
                    records = [
                        (rng.randint(1, 5), rng.randint(2, 90)) for i in range(6)
                    ]
                    records[-1] = (records[0][0], a)
                    text = (
                        f"按时间顺序登记 [编号,数量]，同编号只保留最后一条。记录为 {records}。"
                        if not test
                        else f"按先后到达的更新清单为 {records}，每对括号依次给出编号和新值。相同编号用新值覆盖旧值。"
                    )
                    fields = "count 为不同编号数，answer 为最终数量总和"
                    obj = dict(
                        count=len(dict(records)), answer=sum(dict(records).values())
                    )
                    assert obj["answer"] == sum(
                        v
                        for i, (k, v) in enumerate(records)
                        if k not in [r[0] for r in records[i + 1 :]]
                    )
                else:
                    n = rng.randint(101, 9999)
                    total = n * b
                    text = (
                        f"按件收费，每件{n // 1000}.{n % 1000:03d}元，共{b}件。汇总后四舍五入到分。"
                        if not test
                        else f"订单数量{b}，单价{n // 1000}.{n % 1000:03d}元。只在最后把订单总额按四舍五入转为整数分。"
                    )
                    fields = "mills 为总金额对应的千分之一元个数，answer 为总分数"
                    obj = dict(mills=total, answer=(total + 5) // 10)
                    assert (
                        int(
                            (Decimal(n) * b / 10).quantize(
                                Decimal(1), rounding=ROUND_HALF_UP
                            )
                        )
                        == obj["answer"]
                    )
                question = (
                    text
                    + fields
                    + "。仅输出按上述字段顺序排列的 JSON 对象，值均为整数。"
                )
                key = (domain, tuple(sorted(re.findall(r"-?[0-9]+", text))))
                if key in seen:
                    continue
                seen.add(key)
                break
            target = json.dumps(obj, separators=(",", ":"))
            h = hashlib.sha256(question.encode()).hexdigest()
            yield dict(
                id="calc-" + h[:24],
                domain=domain,
                family=domain,
                question=question,
                target=target,
                origin="new_program",
                reference_sha256=hashlib.sha256(target.encode()).hexdigest(),
                split=split,
            )


if __name__ == "__main__":
    for r in generate():
        print(json.dumps(r, ensure_ascii=False))
