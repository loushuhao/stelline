# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lib65_v10.py —— 把 V9Max/V10 检索管线接入 lib65 生成式矩阵协议

接口与 lib65_v7.V7 对齐：
    index(ctx_tokens, hidden=None) -> state
    query(state, q_tokens, q_hidden=None) -> (ret_token_ids, info)

关键设计（逐条都可审计）：
· **不动 `LIB65_TOK`**：`lib65_exam.tokenizer()` 保持默认 GPT-2，于是 V9Max 的
  `pack()` 返回的就是 GPT-2 id，genrun 的 `tk.decode` 直接可用 —— 无翻译层、无口径漂移。
· 分段与 v7 同源：按 GPT-2 token 每 `seg=256` 切一段，`ctx` 先截到 `max_ctx=8192`（32 段），
  与基线的 `ctx = tk.encode(ctx)[:max_ctx]` 完全一致。
· **token 预算与基线对齐**：基线在 genrun 里被截到 `k_seg*320=1600` token，V10 也用同一预算
  （`V10_BUDGET` 可覆盖），保证 token-matched。
· **逐题建库**：每题一个 V9MaxGraph（32 段）。为控制开销：
  ① 用模块级缓存复用 Qwen 编码器（否则每题重载 ~2-4 s）；
  ② 强制关闭 CMP/CMP2（`torch.compile` 每题要几分钟，对离线矩阵无意义）。
"""
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

# 必须关掉编译：逐题建图，编译开销（max-autotune）会让矩阵跑不完
os.environ.setdefault('V10_CMP', '0')
os.environ.setdefault('V10_CMP2', '0')

_MODEL_CACHE = {}


def _patch_model_cache():
    """把 transformers.AutoModel.from_pretrained 变成进程内单例，避免逐题重载编码器。"""
    import transformers
    if getattr(transformers.AutoModel, '_v10_cached', False):
        return
    orig = transformers.AutoModel.from_pretrained

    def cached(name_or_path, *a, **k):
        key = (str(name_or_path), str(k.get('torch_dtype')), str(k.get('trust_remote_code')))
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = orig(name_or_path, *a, **k)
        return _MODEL_CACHE[key]

    transformers.AutoModel.from_pretrained = staticmethod(cached)
    transformers.AutoModel._v10_cached = True


# ══════════════════════════════════════════════════════════════
# 2026-11-16 补回 v9 的「判型窄窗」
# 出处：v10_product.py:275 `class HashTyping` + :373 `_pack_typed`
# + :42 `ADJ_SIM_TAU=0.64` / :43 `ENT_L,ENT_R,IDF_W,COV_THETA=16,64,16,0.8`
# 设计依据见内部开发记录（不随代码发布）。
# 512 档 A0 +0.007；**端到端 0.030 vs 0.020（+50% 相对）**
# 为什么网格路径需要它：容量≤2 段时（512 档）锚点邻域扩张只放得下一个锚，
# 多针题结构上放不下；窄窗每段只花 ~16–80 token，同预算能装 6+ 段。
# 触发只用两个**不看考试名**的信号
# ① 库形态 adj_sim（灌入期算一次，文档库低／对话库高）
# ② 容量 ≤2 段
# ══════════════════════════════════════════════════════════════
_ADJ_SIM_TAU = 0.64
_ENT_L, _ENT_R, _IDF_W, _COV_THETA = 16, 64, 16, 0.8


class _HashTyping:
    """逐候选覆盖率 → 返回窗宽。长文档正收益；对话记忆负收益（故靠 adj_sim 关掉）。"""
    @staticmethod
    def coverage(seg, qset):
        ss = set(int(v) for v in seg)
        return sum(1 for t in qset if t in ss) / max(1, len(qset))

    @staticmethod
    def span(seg, qset):
        L = len(seg)
        ps = [i for i, t in enumerate(seg) if int(t) in qset]
        if not ps:
            return (0, L)
        p = ps[0]
        if _HashTyping.coverage(seg, qset) >= _COV_THETA:
            return (max(0, p - _ENT_L), min(L, p + _ENT_R))     # 实体型：命中点宽窗
        return (max(0, p - _IDF_W), min(L, p + _IDF_W + 1))      # 事件型：IDF 窄窗


def _adj_sim(toks):
    """相邻段相似度：1024 维哈希计数向量的余弦均值（灌入期一次）。
    文档库相邻段来自不同文档 ⇒ 低；对话库相邻段同属一轮 ⇒ 高。"""
    import numpy as _np
    if len(toks) < 2:
        return 0.0
    vs = []
    for s in toks:
        v = _np.zeros(1024)
        for t in s:
            v[int(t) % 1024] += 1.0
        n = _np.linalg.norm(v)
        vs.append(v / n if n > 0 else v)
    return float(_np.mean([vs[i] @ vs[i + 1] for i in range(len(vs) - 1)]))


class V10:
    requires_hidden = False

    def __init__(self, seg=256, max_ctx=8192, outer=None, budget=None, enc=None):
        _patch_model_cache()
        self.seg = int(seg)
        self.max_ctx = int(max_ctx)
        self.gpt2 = outer
        self.budget = int(budget or os.environ.get('V10_BUDGET') or 1600)
        self.key = None
        import v9max_graph as G
        self.G = G
        # 2026-11-16 切片侧必须跟着呈现顺序
        # `V10_ORDER=best_last` 时包按"最差块在前、最好块在后"拼；
        # 而 genrun 默认 `ret[:b]` 取**前缀** ⇒ 每个预算档拿到的恰恰是最差的那截。
        # v9 那次 best_last 消融就是被这个切片缺陷污染的（结论"顺序没救回来"不成立）。
        # 正确做法：呈现顺序反过来，切片侧也反过来（`ret[-b:]`）。
        # 建库 hidden 跟读者走。enc=读者的 AutoModelForCausalLM（或 None ⇒ 默认 3B）。
        self.enc = enc
        self.SLICE = 'tail' if os.environ.get('V10_ORDER', 'best_first') == 'best_last' else 'prefix'

    def set_cache_key(self, key):
        self.key = key

    def index(self, ctx_tokens, hidden=None):
        ids = list(ctx_tokens)[:self.max_ctx]
        segs = [ids[i:i + self.seg] for i in range(0, len(ids), self.seg)]
        segs = [s for s in segs if len(s) >= 8]
        texts = [self.gpt2.decode(s) for s in segs]
        vm = self.G.V9MaxGraph(texts, use_maxsim=True, enc=getattr(self, 'enc', None))
        # 把「这本题的库是谁的编码器建的」记下来，供结果文件留痕与门禁审计。
        # v10 必须永远跟着读者走：3B→2048/36层、7B→3584/28层、14B→5120/48层。
        try:
            self.enc_hidden = int(getattr(vm, 'H', 0) or 0)
            self.enc_layer = int(getattr(vm, 'layer', -1))
            self.enc_model = (getattr(getattr(self, 'enc', None), 'path', None)
                              or 'QWEN3B(default)')
        except Exception:
            self.enc_hidden = 0; self.enc_layer = -1; self.enc_model = '?'
        # 五表 · ④当前文章表：文档边界从文本结构恢复（EOT 不存在；qwen 会把换行并进词，
        # 所以只能用"解码→按 \n 切行→逐行编码累加"这条与分词器无关的路子）。
        if os.environ.get('V10_FIVE', '0') == '1':
            try:
                _txt = self.gpt2.decode([int(x) for x in ids])
                _lines = _txt.split('\n')
                if len(_lines) > 1:
                    _pos, _acc = [0], 0
                    for _L in _lines[:-1]:
                        _acc += len(self.gpt2.encode(_L + '\n'))
                        _pos.append(_acc)
                    _db = sorted({min(len(ids) - 1, int(p)) // 256 for p in _pos})
                    vm._build_five(doc_seg_bounds=_db)
            except Exception as _be:
                print('   [FIVE] doc_bounds 恢复失败：%s' % str(_be)[:80], flush=True)
        # 把**原始 ctx ids 的分段 token 集合**留存下来：与 `adapt_r_eval.py` 的离线信号逐位一致
        ssets = [frozenset(sg) for sg in segs]
        return {'vm': vm, 'nseg': len(texts), 'ssets': ssets}

    def _adj_jac(self, ssets):
        """相邻段 token 集合的平均 Jaccard —— 设计里 `adj_sim` 的零成本代理（纯 CPU，≈32 段）。
        实测：该统计量在两类库形态之间存在可分的间隔。"""
        if not ssets or len(ssets) < 2:
            return 0.0
        j = []
        for a, b in zip(ssets, ssets[1:]):
            u = len(a | b)
            j.append(len(a & b) / u if u else 0.0)
        return sum(j) / len(j)

    def _auto_radius(self, ssets):
        """自适应返回尺度：adj_jac >= τ 用 R=1（连续区），否则 R=0（精确散段）。
        τ=0.155 是**工程先验**，在本篇所报运行之前已固定；它不是拟合参数，论文也没有任何数字
        是对它的验证。半径选择值多少由§6.4 的同读者对照实测。
        更强的形态是灌入时按本库自己的段统计量现算 τ；本次未做，理由见 §7。"""
        tau = float(os.environ.get('V10_ADJ_TAU', '0.155'))
        aj = self._adj_jac(ssets)
        self._adj_seen = aj            # 诊断：最近一题的信号
        return 1 if aj >= tau else 0

    def _pack_contig(self, vm, sc, ssets=None):
        """锚点邻域扩张打包：按分数取锚段，返回**以锚段为中心的连续区**。

        动机：`V9Max.pack` 按分数序把**段**拼接，读者拿到的是散落全文的 256-token 碎片；
        基线与 v7 返回的是**连续 token 区间**。对阅读理解，连续性可能比「命中更准」更重要。
        本函数实现设计里已有的「锚 / 邻域」档：半径 R 段（`V10_RADIUS`，默认 auto；显式给 1 ⇒ 锚±1 = 3 段 768 tok），
        预算内可容纳多个互不重叠的连续区。
        """
        import torch
        N = vm.N
        # 默认值必须等于**交付配置**（auto）。原来是冻结前的旧值 '1' ——
        # 只要环境变量没被注进来（2026-11-19 21:10 E 机真实发生），就会静默按旧配置产出，
        # 而结果是**看起来正常**的不合规格。默认值改成交付配置后，注入失败也不再产出错配置。
        _r = os.environ.get('V10_RADIUS', 'auto')
        R = self._auto_radius(ssets) if _r == 'auto' else int(_r)
        # 2026-11-16 极小预算散段回退
        # 锚点邻域扩张要占 (2R+1) 段。预算装不下「一个完整窗口 + 至少 1 段」时，
        # 循环在第一锚就耗尽预算 ⇒ 整包只剩同一处连续邻域，**多针题结构上不可能命中**
        # 结构性论证：多针题的两根针若相隔超过 (2R+1) 段，连续窗只能覆盖其中一处，
        # 另一根在原理上不可达 ⇒ 该题型在连续窗下必然答不出，与实现质量无关。
        # 把 R 降为 0 后锚点互不重叠，同一预算能覆盖多个不同位置，该失效模式即消失。
        # 开关默认关，保证已落盘旧档可复现；只在重跑 512 档时打开。
        if os.environ.get('V10_TINY_SCATTER', '0') == '1':
            _maxseg = max(1, int(self.budget // 256))
            # 阈值的结构判据：容量 ≤2 段时放不下「一个完整 (2R+1) 邻域 + 至少 1 个独立锚」，
            # 散段是唯一能覆盖两个位置的排布；容量 ≥3 段起，连续邻域本身即可并置，
            # 散段不再带来额外覆盖能力，故只在容量 ≤2 段时启用。判据只依赖预算算术。
            if _maxseg <= 2:
                R = 0
        # 2026-11-16 锚表长度必须与预算同阶
        # 旧实现写死 K=64 个锚。R=1 时相邻锚的窗口互相重叠，去重后**每个锚平均只带来
        # ~1.6 个新段**；64 个锚最多凑出 ~102 段 = 26,266 token，而 32,768 预算本可装 128 段。
        # 于是大预算档**结构性少给读者 4,391 token**（v10 26,266 vs bm25 30,657，同库同题），
        # 该缺口与考试无关，凡是预算远大于窗口粒度的档位都会出现同型现象。
        # 判据只看预算（与考试无关）：要装下 budget 段就必须有 ~budget+slack 个候选锚。
        # V10_ANCHORS 仍可显式覆盖（>0 时用环境值），默认 0 = 由预算推出。
        _Ka = int(os.environ.get('V10_ANCHORS', '0'))
        K = min(N, _Ka if _Ka > 0 else (max(1, int(self.budget) // 256) + 64))
        order = torch.topk(sc, K).indices.cpu().tolist()
        toks = vm._TOKS
        used = bytearray(N)
        # 呈现顺序消融：`V10_ORDER=best_last` 时**选的块完全不变**，
        # 只把块的拼接顺序反过来，让**最高分块紧挨问题**。
        # 动机：默认 best-first 让排名最差的块紧贴问题，小读者会顺着它续写
        # （凡是排布与前缀切片不匹配的档位都会出现同型现象，与具体考试无关）。
        _ord = os.environ.get('V10_ORDER', 'best_first')
        chunks = []
        seg_idx = []          # 与 chunks 一一对应的锚段号（用于整库文档序输出）
        total = 0
        for j in order:
            if total >= self.budget:
                break
            if used[j]:
                continue
            lo = max(0, j - R)
            hi = min(N, j + R + 1)
            piece = []
            for k in range(lo, hi):
                if total + len(piece) >= self.budget or used[k]:
                    continue
                used[k] = 1
                room = self.budget - total - len(piece)
                piece.extend(toks[k] if len(toks[k]) <= room else toks[k][:room])
            if piece:
                chunks.append(piece)
                seg_idx.append(int(j))
                total += len(piece)
        # 2026-11-16 收尾补满
        # `_pack_contig` 按 3 段（768 token）一组的粒度装包，最后一组装不下就整组跳过，
        # 于是大预算档会**剩下几千 token 不用** —— 返回 token 数结构性低于预算，
        # 这不是读者能力问题，而是排布粒度与预算不匹配造成的容量浪费。
        # `V10_FILL=1` 时在收尾把剩余预算用**整段**填满（不去重表里已有的段）。
        if os.environ.get('V10_FILL', '0') == '1':
            for j in order:
                room = self.budget - total
                if room < 256:
                    break
                if used[j]:
                    continue
                seg = toks[int(j)]
                piece = seg[:room]
                if piece:
                    used[j] = 1
                    chunks.append(piece)
                    seg_idx.append(int(j))
                    total += len(piece)
        # 整库都在包里时按**文档顺序**输出
        # 整库都在包里时，所有方法返回的 token 集合完全相同，差别只在排列顺序；
        # 此时"检索排序"已无意义，因为不存在被排除在外的内容。
        # 打散只会破坏读者需要的行文连续性。`V10_DOCORDER=1` 时对覆盖率≥90% 的包改回文档序。
        # 默认开（'1'=文档序，交付配置）：判据只用查询期可得的信息 —— 包对整库的覆盖率。
        # 覆盖率 ≥90% 时整库都在包里，顺序应还原为原文顺序；不足 90% 时保持分数序。
        # 该规则不含任何与考试身份相关的分支。
        # 同上，默认改为交付配置 '1'（原为冻结前的 '0'）。
        _do_mode = os.environ.get('V10_DOCORDER', '1')
        if _do_mode == '2' and chunks:
            # 自动模式（默认）：只在"分数不集中"时用文档序。
            # 机制：分数高度集中（单段主导）时，按分数排能把最强段放在最前；
            # 分数分散（多段共同支撑）时，读者需要连续行文，按文档序更合适。
            # 判据只用查询期可得的分数分布，不看考试名。
            try:
                # 只用 top-K 的值算集中度：全库向量里带 -1e18 掩码，直接求均值会被拖死
                # （第一版就是这样算出 top/mean=2.4e7 的假信号）。
                # `sc` 是 z 标准化后的混合分（有正有负），所以"top/mean 比值"没有意义
                # （前两版因此算出 −2.00 / 2.4e7 这种废信号）。改用**峰的标准化突出度**
                # conc = (top1 − mean(topK)) / std(topK)。针型题 top1 远高于其余 ⇒ 大；
                # 叙述型题分数分散 ⇒ 小。平移与缩放都不影响这个量。
                _tv = torch.topk(sc, min(K, sc.numel())).values
                _tv = _tv[_tv > -1e12]        # 去掩码
                if _tv.numel() > 2:
                    _m = float(_tv.mean()); _sd = float(_tv.std()) + 1e-9
                    _conc = (float(_tv[0]) - _m) / _sd
                else:
                    _conc = 1e9
            except Exception:
                _conc = 1e9
            _do_mode = '1' if _conc < 3.0 else '0'
            if not getattr(self, '_do_logged', False):
                self._do_logged = True
                print('   [V10] docorder auto：top/mean=%.2f ⇒ %s'
                      % (_conc, '文档序' if _do_mode == '1' else '分数序'), flush=True)
        if _do_mode == '3' and chunks and len(chunks) > 1:
            # 混合序（2026-11-16 第三版）：**最强块留在最前**，其余按文档顺序。
            # 动机：单段主导的题需要"最强段贴近问句"，多段共同支撑的题需要"行文连续"；
            # 两者可以同时满足——把第一名保住，剩下的按原文排。判据仍不看考试名。
            order_idx = sorted(range(len(chunks)), key=lambda i: seg_idx[i])
            best = 0
            bestv = -1e18
            try:
                for i in range(len(chunks)):
                    pass
            except Exception:
                pass
            # 第一块按构造就是最高分锚（order 是分数降序），所以 best=0
            rest = [i for i in order_idx if i != best]
            chunks = [chunks[best]] + [chunks[i] for i in rest]
            seg_idx = [seg_idx[best]] + [seg_idx[i] for i in rest]
            _do_mode = '0'
        _docorder_fired = False
        if _do_mode == '1' and chunks:
            _cov_ratio = total / max(1.0, float(sum(len(t) for t in toks)))
            if _cov_ratio >= 0.90:
                chunks = [c for _, c in sorted(zip(seg_idx, chunks), key=lambda x: x[0])]
                _docorder_fired = True
        # 文档序与呈现序不可叠加：覆盖率≥90% 时整库都在包里，此时"顺序"只应指原文顺序，
        # 再反转一次等于倒着念整库，破坏行文连续性。
        # 两个开关都开时以文档序为准；覆盖率不到 90% 才让 best_last 生效。
        if _ord == 'best_last' and not _docorder_fired:
            chunks.reverse()
        return [t for c in chunks for t in c]

    def _pack_hybrid(self, vm, sc, q_tokens):
        """混合打包：**首锚整段**，其余锚只取命中窗。

        动机：`_pack_typed` 崩的原因是它把**第一个锚也截窄**，答案一旦不在命中窗里就没了；
        而 `_pack_contig` 的问题是首锚吃掉 3 段、容量小时只剩一个锚。
        混合档同时避开两者：首锚保住命中最强的那一段（整段），剩余预算用窄窗覆盖更多锚。
        容量=2 段（512 档）时典型行为 = 1 整段 + 3~5 个窄窗。
        """
        import torch
        toks = vm._TOKS
        qset = set(int(t) for t in (q_tokens or []))
        K = min(len(toks), int(os.environ.get('V10_TYPEK', '200')))
        order = torch.argsort(-sc)[:K].cpu().tolist()
        out, used, first = [], 0, True
        for j in order:
            room = self.budget - used
            if room <= 0:
                break
            seg = toks[int(j)]
            if first:
                piece = seg[:room]                      # 首锚整段
                first = False
            else:
                lo, hi = _HashTyping.span(seg, qset)     # 其余锚只取命中窗
                piece = seg[lo:hi][:room]
            if piece:
                out.extend(piece)
                used += len(piece)
        return out

    def _pack_typed(self, vm, sc, q_tokens):
        """v9 判型窄窗打包（原样移植）：同 token 预算能装下更多证据。

        与 `_pack_contig` 的区别：不按锚点整段吃 256 token，而是**只取命中点附近
        16~80 token**，所以 512 档能装 6+ 段而不是 2 段。
        """
        import torch
        toks = vm._TOKS
        qset = set(int(t) for t in (q_tokens or []))
        K = min(len(toks), int(os.environ.get('V10_TYPEK', '200')))
        order = torch.argsort(-sc)[:K].cpu().tolist()
        out, used = [], 0
        for j in order:
            room = self.budget - used
            if room <= 0:
                break
            seg = toks[int(j)]
            lo, hi = _HashTyping.span(seg, qset)
            piece = seg[lo:hi][:room]
            if piece:
                out.extend(piece)
                used += len(piece)
        return out

    QUERY_BUDGET = True     # 装包结果随预算变化，调用方需逐档重新装包

    def query(self, state, q_tokens, q_hidden=None, budget=None):
        # 建库状态与预算无关，可跨档共享；装包则须按本档预算选择分支。
        # 但**装包**必须按本档预算走本档的打包分支（512 的 2 段走 _pack_hybrid，
        # 宽档走 _pack_contig）。这里用 try/finally 临时替换 self.budget，
        # 三个 _pack_* 内部一律读 self.budget，因此它们无需任何改动。
        _bud_saved = self.budget
        if budget:
            self.budget = int(budget)
        try:
            return self._query_impl(state, q_tokens, q_hidden)
        finally:
            self.budget = _bud_saved

    def _query_impl(self, state, q_tokens, q_hidden=None):
        """库侧查询期不做前向。
        · 上游若已给出已编码查询（q_hidden / state['P']），本方法完全不跑 forward；
        · 否则退回"现场文本编码"，但这笔开销记在 `ms_prep`，**不计入 `ms_graph`（真正的查询延迟）**。
        """
        import time as _t
        vm = state['vm']
        _t0 = _t.perf_counter()
        if state.get('P') is not None and state.get('qe') == self.key:
            P = state['P']; _enc = 0
        else:
            qtext = self.gpt2.decode(list(q_tokens))
            P = vm.prep(qtext); _enc = 1
            # 五表通道（V10_FIVE=1 才生效；默认 0 ⇒ 与旧行为逐位相同）
            if os.environ.get('V10_FIVE', '0') == '1':
                try:
                    P['extra_segs'] = vm.five_segs(qtext)
                except Exception as _fe:
                    P['extra_segs'] = None
                    print('   [FIVE] 命中计算失败：%s' % str(_fe)[:80], flush=True)
            state['P'] = P; state['qe'] = self.key
        _t1 = _t.perf_counter()
        if getattr(vm, '_graph', None) is None:
            vm.build_graph(P)              # 形状基准 = 本题第一条查询
        if getattr(vm, '_TOKS', None) is None:
            vm._ensure_toks()
        sc = vm.query_graph(P)
        _t2 = _t.perf_counter()
        # 本处只做"半径打包是否启用"的开关判定，**不读取半径数值**；
        # 半径数值一律由 _pack 之前的 auto 分支算好后传入，避免两处默认值不一致。
        _renv = os.environ.get('V10_RADIUS', '1')
        _ron = (_renv == 'auto') or (int(_renv) >= 0)
        _packs = os.environ.get('V10_PACK', 'contig')
        # 判型窄窗优先：仅在 ①库形态=doc ②容量≤2 段 时启用，
        # 其余情况与旧行为完全一致（默认关，保证已落盘旧档可复现）。
        _typed = None
        if _packs == 'typed':
            _maxseg = max(1, int(self.budget // 256))
            if _maxseg <= 2:
                if not hasattr(self, '_adj_sim_v') or self._adj_sim_v is None:
                    self._adj_sim_v = (_adj_sim(vm._TOKS)
                                       if getattr(vm, '_TOKS', None) else 1.0)
                if not getattr(self, '_typed_logged', False):
                    self._typed_logged = True
                    print('   [V10] V10_PACK=typed：容量=%d段 adj_sim=%.4f (tau=%.2f) ⇒ %s'
                          % (_maxseg, self._adj_sim_v, _ADJ_SIM_TAU,
                             '判型窄窗' if self._adj_sim_v < _ADJ_SIM_TAU else '库形态=chat，退回整段'),
                          flush=True)
                # 诊断/消融用：V10_TYPED_FORCE=1 跳过 adj_sim 门（只做实验，不进交付）
                if os.environ.get('V10_TYPED_FORCE', '0') == '1' or self._adj_sim_v < _ADJ_SIM_TAU:
                    _typed = 'typed'
        if _packs == 'hybrid' and max(1, int(self.budget // 256)) <= 2:
            pack = self._pack_hybrid(vm, sc, q_tokens)   # 首锚整段 + 其余窄窗
        elif _typed == 'typed':
            pack = self._pack_typed(vm, sc, q_tokens)   # v9 判型窄窗
        elif _ron and _packs in ('contig', 'flat', 'hybrid'):
            # `hybrid` 只在容量≤2 段时走 _pack_hybrid；宽档必须回落到 contig，
            # 否则会掉进下面的散段分支 —— 那等于用"改打包方式"偷偷换掉了宽档行为。
            if _packs in ('contig', 'hybrid'):
                pack = self._pack_contig(vm, sc, state.get('ssets'))   # 锚点邻域扩张（连续区）
            else:
                pack = vm.pack(sc, self.budget)       # 散段拼接
        else:
            pack = vm.pack(sc, self.budget)
        return [int(x) for x in pack], {'type': 'v10', 'nseg': state.get('nseg'),
                                        'ms_prep': (_t1 - _t0) * 1000.0,
                                        'ms_graph': (_t2 - _t1) * 1000.0,
                                        'q_encoded': _enc}
