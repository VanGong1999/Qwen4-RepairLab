from fractions import Fraction as Q
from math import comb
import random, json
from pathlib import Path

g = random.Random(731230)
rows = []
for i in range(32):
    if i < 16:
        a, b, c, d, e, f = [g.randrange(2, 29) for _ in range(6)]
        answer = (Q(a, b) + Q(c, d)) * Q(e, f)
        question = f"精确计算 ({a}/{b} + {c}/{d}) × {e}/{f}，结果约分成最简分数。"
    else:
        red, blue, n = [g.randrange(4, 13), g.randrange(4, 13), g.randrange(2, 5)]
        k = g.randrange(0, n + 1)
        answer = Q(comb(red, k) * comb(blue, n - k), comb(red + blue, n))
        question = f"袋中有 {red} 个红球和 {blue} 个蓝球，球除颜色外相同。从中不放回等概率抽取 {n} 个球，恰有 {k} 个红球的概率是多少？用最简分数表示。"
    target = f"{answer.numerator}/{answer.denominator}"
    rows.append(
        dict(
            id=f"fraction-{i:03}",
            category="rational_arithmetic" if i < 16 else "hypergeometric",
            question=question
            + "只输出一个 JSON 对象，唯一键 answer，值为形如 a/b 的字符串。",
            answer=target,
        )
    )
Path("math-reference.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
