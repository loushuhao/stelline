#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lib65_hipporag.py —— HippoRAG 风格的图检索行（只补 LoCoMo 一门）

为什么要有这一行：设计约束 "待做清单全部真做"，HippoRAG 不能只写在 §7.3 里当"未实现"。
它是唯一按**图遍历**而不是按**候选并集**取证据的代表，也就是本层最像的对手。

★★ 这不是作者的 HippoRAG，必须按 LIMITATIONS 的规矩逐条标注差异：

  原方法（Gutiérrez et al., 2024）：用 LLM 跑 OpenIE 抽 (s, r, o) 三元组 → 建实体图（实体-实体
  关系边 + 实体-段落边）→ 查询时 LLM 抽查询实体 → 在图上跑 Personalized PageRank →
  按段落上的 PPR 质量排序 → 取 top-k 段落。有"识别记忆"式的迭代检索。

  本实现（三处替换，都是因为本机没有可用的 LLM 抽取预算）：
    ① **OpenIE 换成规则抽取**：正则取大写词串 / 数字串 / CJK 连续串，去一张小的句首词停用表。
       原方法用 GPT-3.5-turbo 抽带关系名的三元组；这里**没有关系名**，实体图是共现图。
    ② **实体-实体边 = 同段共现**，权重固定；原方法是 OpenIE 抽出的有向关系边。
    ③ **单轮 PPR**，无迭代检索、无查询改写。
  替代方向一致（都偏向"多跳、可跳跃"的图式召回），但强度必然更弱。
  ⇒ 本行读作 **HippoRAG 的下界近似**，不是 HippoRAG；任何"图检索不行"的结论只能针对本实现。
  这些差异同时写进论文正文与 `05_github/LIMITATIONS.md`。

接口与 lib65_methods 的基线契约一致（见该模块 docstring）：
    index(ctx_tokens, hidden=None) -> state
    query(state, q_tokens, q_hidden=None) -> (ret_tokens:list[int], info:dict)
"""
import math
import re
from collections import Counter, defaultdict

import numpy as np

from lib65_methods import register, BM25

# 句首高频词：规则抽取时最容易误当实体的一批
_STOP = set("""i the a an it so and but well oh yes no that this we you he she they
there here then now what why how when who which if or of to in on at for with
okay ok yeah right sure just also maybe like really very much many some any
""".split())

_RE_CAP = re.compile(r"[A-Z][A-Za-z'\-]{1,}")
_RE_NUM = re.compile(r"\b\d{1,4}\b")
_RE_CJK = re.compile(r"[\u4e00-\u9fff]{2,}")


def _entities(text):
    """规则抽取：大写词串 / 数字串 / CJK 连续串，统一小写，去停用词。"""
    out = []
    for m in _RE_CAP.finditer(text):
        w = m.group(0)
        if len(w) >= 2 and w.lower() not in _STOP:
            out.append(w.lower())
    for m in _RE_NUM.finditer(text):
        out.append(m.group(0))
    for m in _RE_CJK.finditer(text):
        out.append(m.group(0))
    return out


class HippoRAG:
    """HippoRAG 风格图检索（规则 OpenIE 替代版）。段=256 token，与基线同口径。"""

    NAME = 'hippo'
    requires_hidden = False

    def __init__(self, seg=256, n=5, outer=None, alpha=0.5, iters=40, ee_w=0.5):
        self.seg, self.n = seg, n
        self._tk = outer            # 用来把段 token 解码成文本做实体抽取
        self.alpha = alpha          # PPR 重启概率
        self.iters = iters          # 幂迭代轮数（图很小，40 轮足够收敛）
        self.ee_w = ee_w            # 实体-实体边相对权重
        self._bm25 = BM25(seg=seg, n=n)   # 无种子时的回落（会记进 info）

    # ------------------------------------------------------------------ 建图
    def index(self, ctx_tokens, hidden=None):
        segs = [list(ctx_tokens[i:i + self.seg])
                for i in range(0, len(ctx_tokens), self.seg)]
        tk = self._tk
        texts = [tk.decode(s) if tk is not None else '' for s in segs]
        seg_ent = []                       # 每段的实体集合
        ent_id = {}
        for text in texts:
            es = set(_entities(text))
            idxs = set()
            for e in es:
                if e not in ent_id:
                    ent_id[e] = len(ent_id)
                idxs.add(ent_id[e])
            seg_ent.append(idxs)

        nS, nE = len(segs), len(ent_id)
        # 邻接（无向、行归一化后对称化）：段-实体系数 1，实体-实体共现系数 ee_w
        ent_seg = defaultdict(list)        # 实体 -> 出现的段
        for i, es in enumerate(seg_ent):
            for e in es:
                ent_seg[e].append(i)
        co = Counter()                     # 实体对共现次数
        for es in seg_ent:
            esl = sorted(es)
            for a in range(len(esl)):
                for b in range(a + 1, len(esl)):
                    co[(esl[a], esl[b])] += 1

        # 建稀疏字典形式的转移矩阵（节点 0..nS-1 为段，nS..nS+nE-1 为实体）
        N = nS + nE
        adj = defaultdict(float)
        for i, es in enumerate(seg_ent):
            for e in es:
                j = nS + e
                adj[(i, j)] += 1.0
                adj[(j, i)] += 1.0
        for (a, b), c in co.items():
            w = self.ee_w * math.log1p(c)
            adj[(nS + a, nS + b)] += w
            adj[(nS + b, nS + a)] += w
        # 行归一化
        rowsum = np.zeros(N)
        for (i, j), w in adj.items():
            rowsum[i] += w
        rows, cols, vals = [], [], []
        for (i, j), w in adj.items():
            rows.append(i)
            cols.append(j)
            vals.append(w / max(1e-12, rowsum[i]))
        A = (rows, cols, np.asarray(vals, dtype=np.float64), N)

        return {'segs': segs, 'seg_ent': seg_ent, 'ent_id': ent_id,
                'ent_seg': dict(ent_seg), 'A': A, 'nS': nS, 'nE': nE,
                'n': self.n}

    # ---------------------------------------------------------------- 查询
    def query(self, state, q_tokens, q_hidden=None):
        segs = state['segs']
        nS = state['nS']
        if not segs:
            return [], {'n_seg': 0, 'fallback': False}
        n = min(state.get('n', self.n), nS)
        tk = self._tk
        qtext = tk.decode(list(q_tokens)) if tk is not None else ''
        qe = {e for e in _entities(qtext)}
        ent_id = state['ent_id']
        seeds = [ent_id[e] for e in qe if e in ent_id]

        if not seeds:
            # 没有可用种子实体 → 回落到词法（必须记下来，别把回落当图检索的胜利）
            toks, info = self._bm25.query({'segs': segs, 'n': n}, q_tokens, None)
            info['fallback'] = True
            info['n_seed'] = 0
            return toks, info

        rows, cols, vals, N = state['A']
        # 稀疏矩阵乘用的紧凑表示
        order = np.argsort(rows, kind='stable')
        rows = np.asarray(rows)[order]
        cols = np.asarray(cols)[order]
        vals = vals[order]
        indptr = np.zeros(N + 1, dtype=np.int64)
        np.add.at(indptr, rows + 1, 1)
        indptr = np.cumsum(indptr)

        p = np.zeros(N)
        for s in seeds:
            p[nS + s] += 1.0 / len(seeds)
        x = p.copy()
        for _ in range(self.iters):
            y = np.zeros(N)
            for i in range(N):
                a, b = indptr[i], indptr[i + 1]
                if b > a:
                    y[cols[a:b]] += vals[a:b] * x[i]
            x = self.alpha * p + (1.0 - self.alpha) * y
        score = x[:nS]
        order = np.argsort(-score)[:n]
        toks = []
        for i in order:
            toks.extend(segs[int(i)])
        return toks, {'n_seg': nS, 'top': [int(i) for i in order],
                      'tok': len(toks), 'n_seed': len(seeds), 'fallback': False,
                      'type': 'hippo'}


register('hippo', HippoRAG)
