#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""patch_five.py —— 五表接线的两步（设计约束：五表必须是四通道之一）

★注入点已经存在（`v9max_graph.py` 的 `P['extra_segs'] → b_extra`），本补丁只做：
  ① `V9MaxGraph._build_five()`：段粒度建 pos / pos2 / doc_bounds / cur_win（inv 复用 _build_lex 的 CSR）
  ② `V9MaxGraph.five_segs(qtext)`：五表命中 → 段计数 → top keep
  ③ `lib65_v10.py` 在 `vm.prep()` 之后把命中段塞进 `P['extra_segs']`
一律 `V10_FIVE` 门控，**默认 0 = 行为与现在逐位相同**；小样 A/B 验过再翻 1。
"""
import io
import os
import py_compile
import tempfile

OK, FAIL = [], []


def patch(path, pairs, name):
    src = io.open(path, encoding='utf-8').read()
    orig = src
    for old, new in pairs:
        if new in src and old not in src:
            continue
        if src.count(old) != 1:
            FAIL.append('%s：锚点命中 %d 次 —— %r' % (name, src.count(old), old[:70]))
            return
        src = src.replace(old, new, 1)
    if src == orig:
        OK.append(name + '（已是新形态）')
        return
    fd, tmp = tempfile.mkstemp(suffix='.py', dir=os.path.dirname(os.path.abspath(path)))
    os.close(fd)
    io.open(tmp, 'w', encoding='utf-8').write(src)
    try:
        py_compile.compile(tmp, doraise=True)
    except Exception as e:
        FAIL.append('%s：编译失败 %s' % (name, str(e)[:180]))
        os.unlink(tmp)
        return
    os.unlink(tmp)
    io.open(path, 'w', encoding='utf-8').write(src)
    py_compile.compile(path, doraise=True)
    OK.append(name)


FIVE_CODE = '''
    # ══════════ 五表通道（设计约束 2026-11-17：五表必须是四通道之一）══════════
    def _build_five(self, doc_seg_bounds=None):
        """段粒度五表：①pos ②pos2 ③inv（复用 _build_lex 的 CSR）④doc_bounds ⑤cur_win。
        pos/pos2 直接由 CSR posting 推出：posting 按段号升序 ⇒ 最后两个就是最近/次近（O(V)，不碰 nnz）。"""
        import numpy as _np
        V = len(self.term2id)
        self.F_V = int(V)
        self.F_POS = _np.full(V, -1, _np.int32)
        self.F_POS2 = _np.full(V, -1, _np.int32)
        crow = self.crow_np
        _cc = self.ccol
        ccol_np = _cc.detach().cpu().numpy() if hasattr(_cc, 'detach') else _np.asarray(_cc)
        for t in range(V):
            s0 = int(crow[t]); s1 = int(crow[t + 1])
            if s1 > s0:
                self.F_POS[t] = int(ccol_np[s1 - 1])
                self.F_POS2[t] = int(ccol_np[s1 - 2]) if (s1 - s0) >= 2 else -1
        self.F_DEPTH = int(os.environ.get('V65_FIVE_DEPTH', '10'))
        self.F_KEEP = int(os.environ.get('V65_FIVE_KEEP', '10'))
        self.F_WIN = int(os.environ.get('V65_WIN', '32'))
        self.F_DOCB = sorted(set(int(x) for x in (doc_seg_bounds or [0])))
        if os.environ.get('V10_FIVE_LOG', '0') == '1':
            _hit = int((self.F_POS >= 0).sum())
            print('   [FIVE] 建表完成 V=%d 有位置词=%d 段数=%d doc_bounds=%d win=%d depth=%d keep=%d'
                  % (V, _hit, self.N, len(self.F_DOCB), self.F_WIN, self.F_DEPTH, self.F_KEEP),
                  flush=True)

    def five_segs(self, qtext):
        """五表命中（查询期，零前向）：inv 最近 depth 段 + pos/pos2 + 当前窗口 + 当前文章 → 段计数 → top keep。"""
        from msc_eval import toks
        if not hasattr(self, 'F_POS'):
            self._build_five()
        raw = self.tk.encode(qtext)
        tids = [self.term2id.get(x) for x in toks(self.tk.decode([int(v) for v in raw]))]
        tids = [t for t in tids if t is not None]
        hits = {}
        crow, ccol = self.crow_np, self.ccol
        for t in tids:
            s0 = int(crow[t]); s1 = int(crow[t + 1])
            if s1 <= s0:
                continue
            lo = max(s0, s1 - self.F_DEPTH)
            for k in range(lo, s1):                       # ③ inv：最近 depth 个位置
                s = int(ccol[k]); hits[s] = hits.get(s, 0) + 1
            p = int(self.F_POS[t])                        # ① pos：最近位置，权重 2
            if p >= 0:
                hits[p] = hits.get(p, 0) + 2
            p2 = int(self.F_POS2[t])                      # ② pos2：次近位置，权重 1
            if p2 >= 0:
                hits[p2] = hits.get(p2, 0) + 1
        if not hits:
            return []
        w0 = max(0, self.N - self.F_WIN)
        for s in list(hits):                              # ⑤ 当前窗口加成
            if s >= w0:
                hits[s] += 1
        if len(self.F_DOCB) > 1:                          # ④ 当前文章：命中段所在文档的起始段加成
            import bisect as _bs
            for s in list(hits):
                i = _bs.bisect_right(self.F_DOCB, s) - 1
                if i >= 0:
                    d0 = self.F_DOCB[i]
                    if d0 != s:
                        hits[d0] = hits.get(d0, 0) + 1
        top = sorted(hits.items(), key=lambda kv: (-kv[1], kv[0]))[:self.F_KEEP]
        return [int(s) for s, _ in top]
'''


# ---------- ① v9max_final.py：插入五表两个方法 ----------
ANCHOR_LEX = "        self._build_lex()"
if True:
    src = io.open('v9max_final.py', encoding='utf-8').read()
    if 'def _build_five' in src:
        OK.append('①五表方法（已存在）')
    else:
        # 在 _build_lex 调用之后补建表调用；并在 _bm25 定义之前插入两个方法
        patch('v9max_final.py', [(
            ANCHOR_LEX,
            ANCHOR_LEX + "\n        try:\n            self._build_five()\n        except Exception as _e:\n            print('   [FIVE] 建表失败（五表通道不可用）：%s' % str(_e)[:80], flush=True)"
        )], '①a 建表调用')

        patch('v9max_final.py', [(
            "    def _bm25(self, term_ids):",
            FIVE_CODE + "\n    def _bm25(self, term_ids):"
        )], '①b 五表方法体')

# ---------- ② lib65_v10.py：prep 之后注入 extra_segs ----------
patch('lib65_v10.py', [(
    "            P = vm.prep(qtext); _enc = 1",
    "            P = vm.prep(qtext); _enc = 1\n"
    "            # ★五表通道（V10_FIVE=1 才生效；默认 0 ⇒ 与旧行为逐位相同）\n"
    "            if os.environ.get('V10_FIVE', '0') == '1':\n"
    "                try:\n"
    "                    P['extra_segs'] = vm.five_segs(qtext)\n"
    "                except Exception as _fe:\n"
    "                    P['extra_segs'] = None\n"
    "                    print('   [FIVE] 命中计算失败：%s' % str(_fe)[:80], flush=True)"
)], '②v10 注入 extra_segs')

print('=== 结果 ===')
for x in OK:
    print('  ✓ ' + x)
for x in FAIL:
    print('  ✗ ' + x)
raise SystemExit(1 if FAIL else 0)
