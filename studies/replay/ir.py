"""Bounded typed relational IR: original synthetic tasks, no exec/eval/model code.
128 canonical programs x four causal data branches. SQL crosscheck is deliberately
restricted to 64 filter/sort/project cases (integer-cent numeric conversion shared).
"""

import json, hashlib, sqlite3
from decimal import Decimal, InvalidOperation, localcontext, ROUND_HALF_EVEN
from copy import deepcopy
from functools import lru_cache
from jsonschema import Draft202012Validator

OPS = {
    "filter",
    "stable_sort",
    "project",
    "derive_decimal",
    "join",
    "group",
    "unique",
    "window",
    "explode",
}
CMPS = {"gt", "ge", "lt", "le", "eq", "ne", "startswith", "contains"}
RULES = """输入是本轮原创程序生成的小表与安全typed IR流程，不是真实人类/助手/工具历史。严格依给定IR顺序执行，不交换步骤。缺失字段读取为null；投影仍需保留其键并填null；null不等于0/false/空串。
filter: numeric=true时用精确Decimal(str(value))比较，null/缺失不命中任何比较（包括ne）；否则字符串逐字比较，null亦不命中。cmp=gt/ge/lt/le/eq/ne为通常比较，startswith/contains为字符串前缀/子串。
stable_sort: null总在最后，其余按numeric指定数值或文本比较，descending只反转非null排序，完全并列保持输入顺序。
project: 只保留fields按给定字段名，缺失填null，数组保持当前顺序。
derive_decimal: field/other_field为数值列，任一必需操作数缺失/null则target=null；method=add/mul/sub分别两列相加/相乘/相减，abs仅取field绝对值。结果按十进制精确算，保留两位小数（ROUND_HALF_EVEN），JSON字符串不可改成数值。
join: 左表每行按left_key=右表right_key逐字相等匹配，null不匹配null；右表按输入顺序展开所有匹配，不可偷偷去重。kind=inner无匹配丢弃左行；left无匹配保留并把right_fields对应prefix新列置null。只附加指定right_fields，不覆盖原列。
group: 按keys组合（缺失与null归同组），组顺序取首次出现顺序；输出组键和value。agg=count计所有行(含null)，sum/min/max只看field非null值，结果字符串两位小数，若无非null值sum为"0.00"、min/max为null。
unique: 按keys组合保留当前序列第一次出现的行，缺失与null视为同键，不对其余字段另排序。
window: partition_by组合内按当前输入顺序；target写结果。method=running_sum把field非null数值累加为两位字符串，null不加但本行仍输出累计；row_number从1计行；seen_rank按field值在该分区首次出现次序从1编号（null也独立一种），重复值保留原编号；lag取同分区紧前一行field原值(第一行null)，不是上一非null值。不隐式排序。
explode: field为数组则按原元素顺序每项生成一行写target；空数组/null/缺失不生成行；不修改其他字段。
只输出{"rows":[最终行对象...]}，不得附解释/围栏/额外键。JSON字段类型、缺失填null、行顺序与完整结果都必须正确。"""


def canonical_structure(program):
    def walk(x):
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, dict):
            return {
                k: ({"literal_type": type(v).__name__} if k == "literal" else walk(v))
                for k, v in sorted(x.items())
            }
        return x

    return walk(program)


def structure_hash(program):
    return hashlib.sha256(
        json.dumps(
            canonical_structure(program), sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def money(x):
    with localcontext() as c:
        c.prec = 40
        c.rounding = ROUND_HALF_EVEN
        return format(Decimal(x).quantize(Decimal(".01")), ".2f")


def number(x):
    return None if x is None else Decimal(str(x))


def keyvalue(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def keytuple(row, fields):
    return tuple(keyvalue(row.get(k)) for k in fields)


def exact(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return a == b


def predicate(row, op):
    value = row.get(op["field"])
    literal = op["literal"]
    cmp = op["cmp"]
    if value is None:
        return False
    if op.get("numeric", True):
        value = number(value)
        literal = number(literal)
    if cmp == "gt":
        return value > literal
    if cmp == "ge":
        return value >= literal
    if cmp == "lt":
        return value < literal
    if cmp == "le":
        return value <= literal
    if cmp == "eq":
        return (
            exact(value, literal)
            if not isinstance(value, Decimal)
            else value == literal
        )
    if cmp == "ne":
        return (
            not exact(value, literal)
            if not isinstance(value, Decimal)
            else value != literal
        )
    if cmp == "startswith":
        return value.startswith(literal)
    if cmp == "contains":
        return literal in value
    raise ValueError("unknown comparator")


def run_ir(program, left, right):
    if not isinstance(program, list) or not 2 <= len(program) <= 4:
        raise ValueError("only 2..4 bounded IR steps")
    if len(left) > 24 or len(right) > 24:
        raise ValueError("bounded input rows")
    rows = deepcopy(left)
    for op in program:
        name = op.get("op")
        if name not in OPS:
            raise ValueError("non-whitelisted operation")
        if name == "filter":
            if op["cmp"] not in CMPS:
                raise ValueError("unknown comparator")
            rows = [r for r in rows if predicate(r, op)]
        elif name == "stable_sort":
            nonnull = [r for r in rows if r.get(op["field"]) is not None]
            nulls = [r for r in rows if r.get(op["field"]) is None]
            rows = (
                sorted(
                    nonnull,
                    key=lambda r: (
                        number(r[op["field"]]) if op["numeric"] else r[op["field"]]
                    ),
                    reverse=op["descending"],
                )
                + nulls
            )
        elif name == "project":
            rows = [{k: deepcopy(r.get(k)) for k in op["fields"]} for r in rows]
        elif name == "derive_decimal":
            if op["method"] not in ("add", "mul", "sub", "abs"):
                raise ValueError("unknown decimal method")
            for r in rows:
                a = number(r.get(op["field"]))
                b = (
                    number(r.get(op.get("other_field")))
                    if op["method"] != "abs"
                    else None
                )
                if a is None or (op["method"] != "abs" and b is None):
                    v = None
                elif op["method"] == "abs":
                    v = money(abs(a))
                else:
                    v = money(
                        a + b
                        if op["method"] == "add"
                        else (a * b if op["method"] == "mul" else a - b)
                    )
                r[op["target"]] = v
        elif name == "join":
            if op["kind"] not in ("inner", "left"):
                raise ValueError("unknown join kind")
            out = []
            for r in rows:
                k = r.get(op["left_key"])
                matches = [
                    s
                    for s in right
                    if k is not None
                    and s.get(op["right_key"]) is not None
                    and exact(k, s[op["right_key"]])
                ]
                if not matches and op["kind"] == "left":
                    matches = [{}]
                for s in matches:
                    out.append(
                        {
                            **r,
                            **{
                                op["prefix"] + f: deepcopy(s.get(f))
                                for f in op["right_fields"]
                            },
                        }
                    )
            rows = out
        elif name == "group":
            if op["agg"] not in ("count", "sum", "min", "max"):
                raise ValueError("unknown aggregation")
            groups = {}
            for r in rows:
                groups.setdefault(keytuple(r, op["keys"]), []).append(r)
            out = []
            for group in groups.values():
                values = [
                    number(r[op["field"]])
                    for r in group
                    if r.get(op["field"]) is not None
                ]
                if op["agg"] == "count":
                    value = len(group)
                elif op["agg"] == "sum":
                    value = money(sum(values, Decimal(0)))
                else:
                    value = (
                        money(min(values) if op["agg"] == "min" else max(values))
                        if values
                        else None
                    )
                out.append(
                    {
                        **{k: deepcopy(group[0].get(k)) for k in op["keys"]},
                        "value": value,
                    }
                )
            rows = out
        elif name == "unique":
            seen = set()
            out = []
            for r in rows:
                k = keytuple(r, op["keys"])
                if k not in seen:
                    seen.add(k)
                    out.append(r)
            rows = out
        elif name == "window":
            if op["method"] not in ("running_sum", "row_number", "seen_rank", "lag"):
                raise ValueError("unknown window")
            states = {}
            for r in rows:
                k = keytuple(r, op["partition_by"])
                s = states.setdefault(
                    k, {"sum": Decimal(0), "count": 0, "ranks": {}, "previous": None}
                )
                value = r.get(op["field"])
                s["count"] += 1
                if op["method"] == "running_sum":
                    if value is not None:
                        s["sum"] += number(value)
                    result = money(s["sum"])
                elif op["method"] == "row_number":
                    result = s["count"]
                elif op["method"] == "seen_rank":
                    marker = keyvalue(value)
                    if marker not in s["ranks"]:
                        s["ranks"][marker] = len(s["ranks"]) + 1
                    result = s["ranks"][marker]
                else:
                    result = deepcopy(s["previous"])
                s["previous"] = deepcopy(value)
                r[op["target"]] = result
        elif name == "explode":
            out = []
            for r in rows:
                values = r.get(op["field"])
                if values is None:
                    continue
                if not isinstance(values, list):
                    raise ValueError("explode requires array or null")
                for v in values:
                    out.append({**r, op["target"]: deepcopy(v)})
            rows = out
        if len(rows) > 96:
            raise ValueError("bounded intermediate rows")
    return rows


def data_variant(index):
    rows = [
        {
            "key": k,
            "team": team,
            "status": status,
            "amount": amt,
            "score": score,
            "qty": qty,
            "tags": tags,
        }
        for k, team, status, amt, score, qty, tags in [
            ("k1", "甲", "open", "-2.00", 8, 2, ["x", "ax"]),
            ("k1", "甲", "hold", "0.00", 10, 1, ["y"]),
            ("k2", "乙", "open", "10.00", 10, 3, ["x1", "x"]),
            ("k3", "乙", "hold", "10.00", 12, 2, ["z"]),
            ("k4", "甲", "open", "12.50", 15, 2, ["ax", "x1"]),
            ("k0", "丙", "open", "21.00", 2, 1, ["x", "y"]),
        ]
    ]
    right = [
        {"key": k, "label": label, "weight": w}
        for k, label, w in [
            ("k1", "普通", 1),
            ("k2", "优先", 2),
            ("k3", "普通", 1),
            ("k4", "加急", 3),
            ("k0", "优先", 2),
        ]
    ]
    if index == 1:
        rows[0].pop("amount")
        rows[1]["qty"] = None
        rows[1].pop("team")
        rows[2]["key"] = None
        rows[3]["tags"] = None
        rows[4]["score"] = None
    elif index == 2:
        rows[0]["score"] = 0
        rows[1]["score"] = -1
        rows[2]["amount"] = "-10.00"
        rows[3]["amount"] = "0.00"
        rows[4]["qty"] = 0
        rows[2]["tags"] = []
    elif index == 3:
        right.append({"key": "k4", "label": "复核", "weight": 4})
        right.append({"key": "k1", "label": "候补", "weight": 2})
        rows[5]["key"] = "k9"
        rows[4]["status"] = "hold"
        rows.reverse()
    return rows, right


def F(field="amount", cmp="gt", numeric=True, literal="10.00"):
    return dict(op="filter", field=field, cmp=cmp, numeric=numeric, literal=literal)


def S(field="amount", descending=False):
    return dict(op="stable_sort", field=field, numeric=True, descending=descending)


def P(*fields):
    return dict(op="project", fields=list(fields))


def D(method="add", target="derived"):
    d = dict(op="derive_decimal", method=method, field="amount", target=target)
    if method != "abs":
        d["other_field"] = "qty"
    return d


def programs():
    out = []

    def add(group, p):
        out.append((group, p))

    for field in ("amount", "score"):
        for cmp in ("gt", "ge", "lt", "le"):
            for desc in (False, True):
                add(
                    "filter_sort_project",
                    [F(field, cmp), S(field, desc), P("key", "team", field)],
                )
    for method in ("add", "mul", "sub", "abs"):
        for cmp in ("gt", "le"):
            for fields in [("key", "derived"), ("team", "status", "derived")]:
                add("derive_filter_project", [D(method), F("derived", cmp), P(*fields)])
    for kind in ("inner", "left"):
        for cmp in ("gt", "ge", "lt", "le"):
            for desc in (False, True):
                add(
                    "join_filter_sort_project",
                    [
                        dict(
                            op="join",
                            kind=kind,
                            left_key="key",
                            right_key="key",
                            right_fields=["label", "weight"],
                            prefix="j_",
                        ),
                        F("amount", cmp),
                        S("amount", desc),
                        P("key", "amount", "j_label", "j_weight"),
                    ],
                )
    for agg in ("count", "sum", "min", "max"):
        for cmp in ("gt", "le"):
            for keys in [["team"], ["team", "status"]]:
                add(
                    "filter_group_sort",
                    [
                        F("amount", cmp),
                        dict(op="group", keys=keys, agg=agg, field="amount"),
                        S("value", False),
                    ],
                )
    for sortfield in ("amount", "score"):
        for desc in (False, True):
            for keys in [["key"], ["team", "status"]]:
                for cmp in ("gt", "le"):
                    add(
                        "filter_sort_unique_project",
                        [
                            F("amount", cmp),
                            S(sortfield, desc),
                            dict(op="unique", keys=keys),
                            P("key", "team", "amount", "score"),
                        ],
                    )
    for method in ("running_sum", "row_number", "seen_rank", "lag"):
        for cmp in ("gt", "ge", "lt", "le"):
            add(
                "filter_window_project",
                [
                    F("amount", cmp),
                    dict(
                        op="window",
                        method=method,
                        partition_by=["team"],
                        field="amount",
                        target="window",
                    ),
                    P("key", "team", "amount", "window"),
                ],
            )
    for cmp in ("eq", "ne", "startswith", "contains"):
        for agg in ("count", "sum", "min", "max"):
            add(
                "explode_filter_group",
                [
                    dict(op="explode", field="tags", target="tag"),
                    F("tag", cmp, False, "x"),
                    dict(op="group", keys=["team"], agg=agg, field="amount"),
                ],
            )
    for cmp in ("gt", "le"):
        for method in ("add", "mul"):
            for agg in ("count", "sum", "min", "max"):
                add(
                    "filter_derive_sort_group",
                    [
                        F("amount", cmp),
                        D(method),
                        S("derived", True),
                        dict(op="group", keys=["status"], agg=agg, field="derived"),
                    ],
                )
    assert len(out) == 128 and len({structure_hash(p) for g, p in out}) == 128
    return out


@lru_cache(maxsize=1)
def _cached_cases():
    variants = (
        "ties_duplicates",
        "missing_null",
        "negative_zero_empty_arrays",
        "many_match_unmatched_reordered",
    )
    cases = []
    for i, (group, p) in enumerate(programs()):
        h = structure_hash(p)
        for v, name in enumerate(variants):
            left, right = data_variant(v)
            needed = set()
            created = set()
            for op in p:
                for field in ("field", "other_field", "left_key"):
                    if field in op:
                        needed.add(op[field])
                for field in ("fields", "keys", "partition_by"):
                    needed.update(op.get(field, []))
                if "target" in op:
                    created.add(op["target"])
                if op["op"] == "join":
                    created.update(op["prefix"] + field for field in op["right_fields"])
            needed -= created
            left = [
                {key: value for key, value in r.items() if key in needed} for r in left
            ]
            if not any(op["op"] == "join" for op in p):
                right = []
            cases.append(
                dict(
                    case_id=f"ir{i:03d}-{name}",
                    structure_hash=h,
                    operator_family=group,
                    structural_variant=name,
                    program=deepcopy(p),
                    left=left,
                    right=right,
                )
            )
    return cases


def build_cases():
    return deepcopy(_cached_cases())


def solve(c):
    return {"rows": run_ir(c["program"], c["left"], c["right"])}


def sqlite_crosscheck(c):
    """Independent relational filter/order/projection, no arbitrary SQL from model.
    Decimal-to-integer cents conversion shared; not an independent Decimal oracle.
    """
    if c["operator_family"] != "filter_sort_project":
        return None
    f, s, p = c["program"]
    field = f["field"]
    if field not in ("amount", "score") or s["field"] != field:
        raise ValueError("SQL scope")
    cmp = {"gt": ">", "ge": ">=", "lt": "<", "le": "<="}[f["cmp"]]
    direction = "DESC" if s["descending"] else "ASC"
    with sqlite3.connect(":memory:") as db:
        db.execute(
            "CREATE TABLE t (idx INTEGER PRIMARY KEY, numeric_value INTEGER, payload TEXT)"
        )
        for i, r in enumerate(c["left"]):
            db.execute(
                "INSERT INTO t VALUES (?,?,?)",
                (
                    i,
                    None if r.get(field) is None else int(number(r[field]) * 100),
                    json.dumps(r, ensure_ascii=False),
                ),
            )
        query = (
            "SELECT payload FROM t WHERE numeric_value "
            + cmp
            + " ? ORDER BY numeric_value "
            + direction
            + ", idx ASC"
        )
        result = []
        for (payload,) in db.execute(query, (int(number(f["literal"]) * 100),)):
            row = json.loads(payload)
            result.append({k: row.get(k) for k in p["fields"]})
    return {"rows": result}


def schema_for(value):
    if isinstance(value, dict):
        return {
            "type": "object",
            "properties": {k: schema_for(v) for k, v in value.items()},
            "required": list(value),
            "additionalProperties": False,
        }
    if isinstance(value, list):
        return {
            "type": "array",
            "items": {"type": "object"} if value and isinstance(value[0], dict) else {},
        }
    return {
        "type": "null"
        if value is None
        else (
            "boolean"
            if type(value) is bool
            else ("integer" if type(value) is int else "string")
        )
    }


def strict_json(text):
    def pairs(items):
        d = {}
        for k, v in items:
            if k in d:
                raise ValueError("duplicate JSON key")
            d[k] = v
        return d

    return json.loads(
        text,
        object_pairs_hook=pairs,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite JSON")),
    )


def verify_answer(case_id, text):
    cases = {c["case_id"]: c for c in _cached_cases()}
    if case_id not in cases:
        return {"status": "pending", "reason": "unknown fixed case"}
    try:
        expected = solve(cases[case_id])
        answer = strict_json(text)
        Draft202012Validator(schema_for(expected)).validate(answer)
        ok = exact(answer, expected)
        return {
            "status": "pass" if ok else "fail",
            "scope": "complete_requested_typed_IR_final_rows_only",
            "reason": "schema and exact typed final rows match safe program"
            if ok
            else "row/key/type/value/order mismatch",
            "human_verified": False,
            "reasoning_verified": False,
            "independent_of_Qwen": True,
        }
    except Exception as error:
        return {
            "status": "fail",
            "reason": type(error).__name__,
            "scope": "complete_requested_typed_IR_final_rows_only",
            "human_verified": False,
        }
