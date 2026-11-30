# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LIB65 统一指标（六考试 × 五方法 同口径）

五指标：
  ① 覆盖 coverage  = A1-token（答案内容词 ≥80% 出现在返回文本）
  ② token  ret_tok = 平均返回 token 数
  ③ 污染 pollution = ret_tok / ans_tok（污染比）
  ④ 鲁棒 robustness= 加噪后覆盖保持率（单独实验）
  ⑤ 效率 efficiency= coverage / ret_tok
辅：A1-strict / A1-any（诊断用，不作主指标）
"""
import re

STOP = set('a an the of in on at to for and or is was are were be been being it its '
           'this that these those i my me you your he she his her they their we our '
           'from with as by not no do does did have has had'.split())


def norm(s):
    s = str(s).lower()
    s = ''.join(c if c.isalnum() or c.isspace() else ' ' for c in s)
    return ' '.join(s.split())


def cw(s):
    return [w for w in norm(s).split() if w not in STOP and len(w) > 1]


def a1_token(ans, txt, th=0.8):
    c = cw(ans)
    if not c:
        return False
    S = set(cw(txt))
    return sum(1 for w in c if w in S) / len(c) >= th


def cover_strict(ans, txt):
    """严格「答案在不在包里」——无阈值、无粘连误判、不用分词器（）。

    判定：金标的**内容词**（norm→去停用词→去 1 字符）是否按顺序全部出现在包的
    内容词序列里（不要求相邻）。
      · 粘连不误判：'office' vs 包里的 'officebuilding' ⇒ 词表里没有独立的 office ⇒ False
      · 停用词不误伤：金标 'The Tornado Watch' 视为 ['tornado','watch']，包里有 ⇒ True
      · 无 0.8 阈值：'在' 或 '不在'，不做程度判断（模糊情形交给 reader 板判分）
      · 金标内容词为空（如 'no'、单字符）时回退为**整词匹配**：norm(gold) 作为独立词出现
    返回 True / False / None（None = 金标为空，无法判定）
    """
    gn = norm(ans)
    if not gn:
        return None
    g = cw(ans)
    t = cw(txt)
    if not g:
        # 金标内容词为空（'no' 在停用词表、或单字符）⇒ 回退成**整词**匹配。
        # 注意这里必须用 norm 后的**原始词表**，不能再用 cw（否则 'no' 又被剔掉）。
        return gn in norm(txt).split()
    i = 0
    for w in t:
        if i < len(g) and w == g[i]:
            i += 1
            if i == len(g):
                return True
    return False

def a1_strict(ans, txt):
    a = norm(ans)
    return a in norm(txt) if a else False


def a1_any(ans, txt):
    c = cw(ans)
    if not c:
        return False
    S = set(cw(txt))
    return any(w in S for w in c)


def item_metrics(ans, ret_text, ret_tok, ans_tok):
    return {'cov': bool(a1_token(ans, ret_text)),
            'strict': bool(a1_strict(ans, ret_text)),
            'any': bool(a1_any(ans, ret_text)),
            'ret_tok': int(ret_tok), 'ans_tok': int(ans_tok)}


def aggregate(rows, ans_tok_mean=None):
    n = max(1, len(rows))
    cov = sum(1 for r in rows if r['cov']) / n
    st = sum(1 for r in rows if r['strict']) / n
    an = sum(1 for r in rows if r['any']) / n
    tok = sum(r['ret_tok'] for r in rows) / n
    at = ans_tok_mean if ans_tok_mean is not None else (sum(r['ans_tok'] for r in rows) / n)
    return {'N': len(rows), 'coverage': round(cov, 4), 'strict': round(st, 4),
            'any': round(an, 4), 'ret_tok': round(tok, 1),
            'ans_tok': round(at, 2),
            'pollution': round(tok / max(1e-9, at), 2),
            'efficiency': float('%.2e' % (cov / max(1e-9, tok)))}
