# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lib65_genrun.py —— 生成式基线矩阵单格跑分（Qwen 基座）

每格协议：
  检索 top-k=5 段（v6.5 为其自然返回） → Qwen 读问题+检索内容生成答案
  → A1-token/strict/any 判分 + 检索 token/上下文 token/污染比

用法：
  python3 lib65_genrun.py --exam ruler --method bm25 --n 100
  python3 lib65_genrun.py --exam longmemeval --method ours --n 100
产出：
  results/G_<method>_<exam>.json
"""
import argparse
import json
import os
import sys
import time

# 脚本自己所在的目录必须**优先于**下面这些外来路径。
# 原来这三行把人家的 LIB65 放在 sys.path[0]，于是在 LIB65_W3 / LIB65_W4 上运行时
# `import lib65_exam` 拿到的是**别人家目录**里的旧副本（只有 6 个考试、没有 2wiki），
# 于是 2wiki 的格子一律报"未知考试 2wiki"，看起来像"这台机器不支持 2wiki"。
# 与 （BASE 写死别的机器路径）是同一族错误。
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in ('<DATA_ROOT>', '<DATA_ROOT>', '.'):
    if os.path.abspath(_p) != _HERE and _p not in sys.path:
        sys.path.append(_p)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import lib65_exam as X
import lib65_metrics as M

# 每张成绩单自报"是哪一版 lib65_v10.py 跑的"
# 同一个 cfg 在不同代码版本下结果不同（例：文档序与呈现序的叠加规则改过一次），
# 只记 cfg 无法复现，所以把该模块的 md5 一并落档。
def _code_md5(path):
    import hashlib
    try:
        with open(path, 'rb') as fh:
            return hashlib.md5(fh.read()).hexdigest()[:12]
    except Exception:
        return ''


_V10_CODE_MD5 = _code_md5(os.path.join(_HERE, 'lib65_v10.py'))

# 质变点：允许用环境变量覆盖 v6.5 旋钮（不改进代码默认值也能跑候选配置）
def _apply_env_overrides():
    import vmi_v65 as L
    m = {'V65_ENTITY_W': 'ENTITY_W', 'V65_FLAT_KEEP': 'FLAT_KEEP',
         'V65_SHARP_KEEP': 'SHARP_KEEP', 'V65_TOP_SEG': 'TOP_SEG',
         'V65_FIVE_KEEP': 'FIVE_KEEP', 'V65_FIVE_DEPTH': 'FIVE_DEPTH'}
    for k, attr in m.items():
        v = os.environ.get(k)
        if v:
            setattr(L, attr, int(v))
    if os.environ.get('V65_ANCHOR_FIRST'):
        L.ANCHOR_FIRST = os.environ['V65_ANCHOR_FIRST'] == '1'
    if os.environ.get('V65_ANCHOR_NEIGHBORS'):
        L.ANCHOR_NEIGHBORS = os.environ['V65_ANCHOR_NEIGHBORS'] == '1'
    if os.environ.get('V65_TIE_BY_SCORE'):
        L.TIE_BY_SCORE = os.environ['V65_TIE_BY_SCORE'] == '1'

# BASE 必须跟着本文件所在目录走：写死 A 机的路径会让 C/D（工作目录 LIB65_W3/W4）
# 指向一个陈旧的半份 LIB65 —— lib65_extra.py 判假 ⇒ bm25_b1600/trunc_*/random_seg/win/prox 全部"未注册"，
# 且 RES=BASE/results 会把默认输出写到那个陈旧目录（D 的 no-rerank 结果就这么写错过）。
BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, 'results')
K_SEG = 5


def strat_pick(items, n):
    buckets = {}
    for it in items:
        buckets.setdefault(it['subset'], []).append(it)
    keys = sorted(buckets)
    picked, i = [], 0
    while len(picked) < n and keys:
        k = keys[i % len(keys)]
        if buckets[k]:
            picked.append(buckets[k].pop(0))
        else:
            keys = [x for x in keys if buckets[x]]
            if not keys:
                break
        i += 1
    return picked


_LIB = {}            # ctx 指纹 -> 索引状态
_LIB_ORDER = []
N_BUILD = 0


def _ctx_key(method, max_ctx, ctx):
    """上下文指纹：只由 (方法, max_ctx, ctx 的 token 序列) 决定，与问题无关。"""
    import hashlib
    import numpy as _np
    h = hashlib.blake2b(_np.asarray(ctx, dtype=_np.int32).tobytes(), digest_size=8).hexdigest()
    return '%s|%d|%s' % (method, max_ctx, h)


def _get_state(meth, key, ctx, cap):
    """有缓存就复用（记 built=0），没有才真建（built=1）。"""
    global N_BUILD
    st = _LIB.get(key)
    if st is not None:
        return st, 0
    st = meth.index(ctx, None)
    N_BUILD += 1
    if cap and cap > 0:
        _LIB[key] = st
        _LIB_ORDER.append(key)
        while len(_LIB_ORDER) > cap:
            _LIB.pop(_LIB_ORDER.pop(0), None)
    return st, 1


# 文献基线一次性注册：BGE-M3 / bge-reranker-v2-m3 / RRF(BM25⊕BGE)
try:
    import lib65_methods as _M_LIB
    import lib65_bge as _BGE
    _BGE.register_all(_M_LIB)
except Exception as _e:      # 缺权重/缺包时不影响其他方法
    print('  [genrun] BGE 基线未注册：%s' % str(_e)[:80])


def _PROMPT_OVERHEAD(ntok, question):
    """估计 prompt 里除「检索包」以外的 token 数（system + 模板 + 问句 + 答题提示）。

    为什么必须估而不写死：模板是 `Context:\n{ctx}\n\nQuestion: {q}\n\nAnswer concisely:`，
      问句长度逐题不同。写死 64 会在长问句的题上失效，而失效的后果是**问句被截掉**，
      读者于是续写上下文——这个失效模式在归档里长得像"方法在这档崩了"，极难分辨。
    """
    if ntok is None:
        return 64
    try:
        base = len(ntok('Context:\n\n\nQuestion: \n\nAnswer concisely:'))
        return int(base + len(ntok(str(question))) + 8)
    except Exception:
        return 64


def build_method(name, tk, max_ctx=8192, kseg=None, enc=None):
    import lib65_methods as M
    import lib65_methods as METH      # 方法注册表就是 lib65_methods 模块（register() 写进去的）
    for mod in ('lib65_dense', 'lib65_hybrid', 'lib65_memverse', 'lib65_memverse_full',
                'lib65_ours_v6', 'lib65_extra', 'lib65_hipporag', 'lib65_hipporag2'):
        p = os.path.join(BASE, mod + '.py')
        if os.path.exists(p):
            try:
                __import__(mod)
            except Exception as e:
                print('[WARN] %s: %s' % (mod, str(e)[:100]))
    if name == 'v7':
        import lib65_v7 as V7M
        import lib65_model as MD
        return V7M.V7(hid=MD.Hidden.get(), max_ctx=max_ctx, outer=tk)
    if name == 'ours':
        import lib65_ours as O
        import lib65_model as MD
        return O.Ours65(hid=MD.Hidden.get(), max_ctx=max_ctx, outer=tk)
    if name == 'v10':
        from lib65_v10 import V10
        # ★design note §：`V10_SEG` 可覆盖分段长度（默认 256，旧结果不变）。
        #   中文用 GPT-2 token 切段时每段覆盖的字符数远少于英文 ⇒ 段密度偏稀。
        return V10(seg=int(os.environ.get('V10_SEG', 256)), max_ctx=max_ctx,
                   outer=tk, enc=enc)
    if name == 'ours_v6':
        cls = METH.get(name)
        import lib65_model as MD
        return cls(hid=MD.Hidden.get(), max_ctx=max_ctx, outer=tk)
    cls = METH.get(name)
    if getattr(cls, 'requires_hidden', False):
        import lib65_model as MD
        # 同一族错误的第三处：原来这里只传 hid，n/budget 全丢 ⇒
        # dense 的 `__init__(hid, seg, n=5, bs)` 永远 n=5，四档同条件。
        try:
            import inspect as _insp
            _ps2 = _insp.signature(cls.__init__).parameters
            _kw2 = {'hid': MD.Hidden.get()}
            if kseg and 'n' in _ps2:
                _kw2['n'] = int(kseg)
            if kseg and 'budget' in _ps2:
                _kw2['budget'] = int(kseg) * 256
            return cls(**_kw2)
        except Exception as _e2:
            print('  [genrun] %s(hidden) 传参失败：%s' % (name, str(_e2)[:60]))
            return cls(hid=MD.Hidden.get())
    # 基线也必须吃 --k-seg：`BM25.__init__(n=5)` 把段数写死 5，
    # 而这里原来是无参 `cls()` ⇒ 基线永远只返回 5 段≈1,280 token，
    # 预算轴对它们完全失效（5120/32768 两档与 1280 档一模一样）。
    # 这是 P3 同族错误：参数存在 ≠ 参数生效。
    #
    # 2026-11-15 第二次修
    # 光传 `n` 不够：lib65_bge 的 `_Base` 另有 `budget=1600` 上限，`_fill()` 只看 budget；
    # lib65_extra 的 `_Base` 只有 `budget` 没有 `n`，无参 `cls()` ⇒ budget 恒 1,600。
    # 现在按**构造器实际接受哪些形参**逐个传：n=段数，budget=段数×256=max(预算)。
    # 两边一起给不冲突：bge 系 n 与 budget 都要，装填类只认 budget、n 收下但不看。
    if kseg:
        import inspect
        try:
            _ps = inspect.signature(cls.__init__).parameters
            _kw = {}
            if 'n' in _ps:
                _kw['n'] = int(kseg)
            if 'budget' in _ps:
                _kw['budget'] = int(kseg) * 256
            if 'outer' in _ps:          # 需要解码文本的方法（如 hippo 的实体抽取）
                _kw['outer'] = tk
            if _kw:
                return cls(**_kw)
        except Exception as _e:
            print('  [genrun] %s 传 n/budget 失败：%s' % (name, str(_e)[:60]))
    return cls()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exam', required=True)
    ap.add_argument('--method', required=True)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--max-ctx', type=int, default=8192)
    ap.add_argument('--k-seg', type=int, default=K_SEG)
    # ：把「库长」与「召回预算」拆开。--max-ctx 只决定**文档入库多长**，
    # --budget 决定**召回多少 token 给读者**（4 档预算轴就是它）。
    ap.add_argument('--budget', type=int, default=0,
                    help='召回预算（token）；0=用旧口径 k_seg*320 与 V10_BUDGET')
    # 多档一次跑完：窗口预算只影响返回，入库与预算无关。
    # 建库占成本 ~95%（∞Bench 131k：建库 11,455 ms/题 vs 查询 515 ms/题）
    # ⇒ 4 档必须共享 1 次建库、1 次查询，再按档切片。
    ap.add_argument('--budgets', default='',
                    help='逗号分隔多档预算，如 512,1280,5120,32768（一次建库、按档切片）')
    # 库不是实验变量，库就是考试本身。
    # 考试题库 1 篇 → 库 1 篇；考试 1 万篇 → 库 1 万篇。长上下文考试每题自带的那段
    # 文档/会话，长度由考试决定，**不得截断**——截断会让「答案落在截断线内」的题变简单、
    # 「答案落在截断线外」的题变成不可能，实测 HELMET v10 因此从 0.4675 掉到 0.0372（12.6×）。
    # ⇒ --lib-full 让库=文档全长，仅保留 --lib-cap 作为**防 OOM 的安全上限**（不是实验轴）；
    # 真正的实验轴是 --budget（召回预算 4 档 512/1280/5120/32768）。
    ap.add_argument('--lib-full', action='store_true',
                    help='库侧不截断：库=文档全长（仅受 --lib-cap 安全上限约束）')
    ap.add_argument('--lib-cap', type=int, default=40000,
                    help='库长安全上限（防 OOM，不参与实验设计）。默认 40000 已覆盖 7 考试中 6 个的全长')
    # 只测检索时延（不生成）：用于测量「库变全长」后的建库/查询成本，以及零生成平面。
    ap.add_argument('--retr-only', action='store_true',
                    help='只跑检索阶段，不做 reader 生成（测时延 / 零生成平面）')
    ap.add_argument('--ctx-empty', action='store_true',
                    help='闭卷臂：返回包置空，其余口径（reader/prompt/判分）完全不变')
    # 分片（调度优化）：把一个大格按题序拆到多台并行跑，最后 merge_shards.py 合并。
    # 动机：∞Bench 单格 23.1 h，加机器对它无用；切 4 片后 5.8 h。
    # `i % N == shard` 轮转分配，保证每个分片的子集分布与全量一致。
    ap.add_argument('--shard', default='', help='分片，形如 "0/4"；空=不分片')
    ap.add_argument('--subset', default='',
                    help='只跑指定子集，逗号分隔；空=全部（按子考试定向研究用）')
    # 通用环境变量注入（消融开关用）：--setenv V10_ORDER=best_last
    # 在 build_method 之前生效，所以能影响 V10.__init__ 读到的东西。
    ap.add_argument('--setenv', action='append', default=[],
                    help='KEY=VAL，可重复；在构建方法之前写入环境')
    ap.add_argument('--out')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--reader-path', default=None, help='reader 权重目录（默认 QWEN3B）')
    ap.add_argument('--reader-kind', default='qwen', choices=['qwen','cgpt','chet'],
                    help='reader 类型：qwen=AutoModelForCausalLM；cgpt/c-het=自训 124M 臂')
    ap.add_argument('--reader-dyn', default='dyn0', choices=['dyn0','dyn1'],
                    help='c-het 动态扩增：dyn0=prefix-free；dyn1=拼左侧 511 真实 token')
    ap.add_argument('--reader-max-in', type=int, default=0,
                    help='读者输入上限；0=按种类默认（Qwen 32768 / c-gpt,c-het 4096）')
    ap.add_argument('--lib-cache', type=int, default=16,
                    help='同一份上下文只建一次库（部署口径：索引属于语料，不属于问题）。0=关闭。'
                         'LoCoMo 的 1542 题只对应 10 份不同上下文 ⇒ 复用比 154×。')
    ap.add_argument('--resume', action='store_true',
                    help='自愈补跑：--out 已存在时，只跑缺失的 qid，再按原题序合并写回。'
                         '并发跑 V10 时的 CUDA OOM 会**静默丢题**（genrun 的异常分支只打印不落盘），'
                         '同一个考试的格子因此 N 不一致；补跑只补缺口，不改已落盘的判定。')
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)

    _apply_env_overrides()
    # 切段分词器必须与目标读者同源。
    # Qwen 系读者 → qwen；c-gpt / c-het 是 GPT-2 族 → gpt2。
    # 必须在 X.tokenizer() **首次调用之前**写入环境（tokenizer 有全局缓存）。
    _tk_target = 'gpt2' if str(getattr(args, 'reader_kind', 'qwen')) in ('cgpt', 'chet') else 'qwen'
    os.environ['LIB65_TOK'] = _tk_target
    print('   [genrun] 切段分词器 = %s（目标读者=%s）'
          % (_tk_target, getattr(args, 'reader_kind', 'qwen')), flush=True)
    tk = X.tokenizer()                      # 按上行的目标读者选择
    _items = X.load_items(args.exam, n=None)
    items = _items if args.all else strat_pick(_items, args.n)

    # 定向子集：研究只打「明显难 / 已知有问题」的子集，不跑全格。
    if str(getattr(args, 'subset', '') or '').strip():
        _want = set(x.strip() for x in str(args.subset).split(',') if x.strip())
        _nb = len(items)
        items = [it for it in items if it.get('subset') in _want]
        print('   [genrun] 定向子集 %s：%d → %d 题' % (','.join(sorted(_want)), _nb, len(items)), flush=True)
        assert items, '--subset 过滤后无题，检查子集名'

    # ---- 补跑：把已落盘的逐题行读进来，只跑缺的 qid，最后按原题序合并 ----
    _done = {}
    if args.resume and args.out and os.path.exists(args.out):
        try:
            _old = json.load(open(args.out))
            for _r in (_old.get('rows') or []):
                if _r.get('qid') is not None:
                    _done[_r['qid']] = _r
            print('  [resume] %s 已有 %d 行，本次只补缺失 qid（题集 %d）'
                  % (os.path.basename(args.out), len(_done), len(items)), flush=True)
        except Exception as _e:
            print('  [resume] 读取失败 %s ⇒ 按全量重跑' % str(_e)[:80], flush=True)
            _done = {}

    # 库长口径（design note：库=考试本身，不可调）：--lib-full 时库=文档全长，只受 --lib-cap 安全上限。
    _lib_cap = int(getattr(args, 'lib_cap', 0) or 0)
    if getattr(args, 'lib_full', False):
        args.max_ctx = _lib_cap if _lib_cap > 0 else (1 << 40)
        print('   [genrun] 库=文档全长（安全上限 %s）' % (str(_lib_cap) if _lib_cap > 0 else '∞'), flush=True)

    for _kv in (getattr(args, 'setenv', None) or []):
        if '=' in _kv:
            _k, _v = _kv.split('=', 1)
            os.environ[_k] = _v
            print('   [genrun] setenv %s=%s' % (_k, _v), flush=True)
    # 预算必须在 build_method **之前**落进环境：V10 在 __init__ 里读 V10_BUDGET
    # （`self.budget = int(budget or os.environ.get('V10_BUDGET') or 1600)`）。
    # 曾经把它设在 build_method 之后 ⇒ V10 永远用默认 1600，5120/32768 两档被静默削平
    # （实测 ret_tok 卡在 1600、ms_qry 三档完全相同）。这是接线错误，不是方法差异。
    # 分片解析：--shard i/N
    _sh_i, _sh_n = 0, 1
    if str(getattr(args, 'shard', '') or '').strip():
        _a, _b = str(args.shard).split('/')
        _sh_i, _sh_n = int(_a), int(_b)
        assert 0 <= _sh_i < _sh_n, '--shard 越界'
        print('   [genrun] 分片 %d/%d（只跑 idx %% %d == %d 的题）' % (_sh_i, _sh_n, _sh_n, _sh_i), flush=True)

    _budgets = []
    if str(getattr(args, 'budgets', '') or '').strip():
        _budgets = sorted({int(x) for x in str(args.budgets).split(',') if x.strip().isdigit()})
    if not _budgets:
        _budgets = [int(getattr(args, 'budget', 0) or 0) or (args.k_seg * 320)]
    _maxb = max(_budgets)
    os.environ['V10_BUDGET'] = str(_maxb)
    _kseg_eff = max(int(args.k_seg), (_maxb + 255) // 256)   # 段=256 token
    if _kseg_eff != int(args.k_seg):
        print('   [genrun] k_seg %d → %d（为覆盖最大预算 %d：每段 256 token）'
              % (args.k_seg, _kseg_eff, _maxb), flush=True)
    args.k_seg = _kseg_eff
    meth = build_method(args.method, tk, args.max_ctx, kseg=_kseg_eff)
    print('   [genrun] 方法=%s 段数 n=%s（预算 %d 需要 ≥%d 段）'
          % (args.method, getattr(meth, 'n', '-'), _maxb, _kseg_eff), flush=True)
    _v10b = int(getattr(meth, 'budget', 0) or 0)
    if args.method == 'v10' and _v10b != _maxb:
        print('   [genrun] 警告：V10.budget=%d 与目标最大预算 %d 不一致' % (_v10b, _maxb), flush=True)
    # reader 三选一：Qwen（默认）/ c-gpt / c-het。
    # c-gpt、c-het 是 124 M 级自训臂，词表同为 GPT-2；它们的 prompt 模板、包内容、判分
    # 与 Qwen 完全同一口径，只换模型本体，否则读者轴不成立。
    _rk = getattr(args, 'reader_kind', 'qwen')
    if getattr(args, 'retr_only', False):
        class _NullReader:      # 零生成：只为把检索时延单独量出来，不产生任何 reader 效应
            def answer(self, pairs, bs=1):
                return ([''] * len(pairs), {'ms': 0.0, 'retr_only': True, 'n': len(pairs)})

            def ntok(self, s):
                return len(self._tk.encode(s or '')) if s else 0
        rd = _NullReader()
        rd._tk = tk
    elif _rk in ('cgpt', 'chet'):
        from lib65_reader_c import ReaderC
        rd = ReaderC.get(_rk, args.reader_path, dyn=getattr(args, 'reader_dyn', 'dyn0'),
                         max_in=(int(getattr(args, 'reader_max_in', 0) or 0) or 4096))
    else:
        from lib65_qwen import Reader
        rd = Reader.get() if not args.reader_path else Reader.get(path=args.reader_path)
    print('   [genrun] reader=%s kind=%s' % (args.reader_path or 'QWEN3B(default)', _rk), flush=True)
    # v10 的建库 hidden 必须来自本平面的读者 ⇒ 读者一建好就注入。
    # 3B 平面注入的就是 QWEN3B（与旧行为逐位一致，不产生返工）；7B/14B 平面换成各自基座。
    if hasattr(meth, 'enc') and getattr(args, 'reader_path', None):
        meth.enc = rd
        print('   [genrun] v10 编码器 ← 读者本体（%s）' % (args.reader_path or 'QWEN3B(default)'), flush=True)

    # 预算轴：窗口预算只影响返回，与入库无关。
    # 旧实现把「库长」当窗口档（ctx[:max_ctx]）已废；现在题库全长入库，
    # 每题只建一次库、只查询一次拿到完整排名，再按各档预算切片交读者。
    # 实测 ∞Bench 131k：建库 11,455 ms/题 vs 查询 515 ms/题 ⇒ 建库占 96%，
    # 4 档共享一次建库是必须的（否则 4×12.6 h 不可接受）。
    # 读者窗口上限：Qwen2.5-3B = 32768；c-gpt / c-het = 4096。
    # ⇒ 5120 与 32768 两档对自训臂是**窗口外推**，必须标注，禁止与 Qwen 同档混排比较。
    _rmi = int(getattr(args, 'reader_max_in', 0) or 0)
    if _rmi <= 0:
        # 口径④：Qwen2.5-3B 窗口 32768；c-gpt / c-het 窗口 4096
        _rmi = 4096 if _rk in ('cgpt', 'chet') else 32768
    # 以**读者自己声明的**窗口为准：`--reader-max-in` 只是我们的期望值，
    # `rd.max_in` 才是 `truncation=True, max_length=?` 真正用的那个数。两者不一致时取小，
    # 否则"按 32768 裁包"会被一个 4096 的读者悄悄再截一次，而日志上看起来一切正常。
    _rd_declared = int(getattr(rd, 'max_in', 0) or 0)
    _rd_max_in = _rmi
    if _rd_declared and _rd_declared != _rmi:
        # 实测：C 机上这个 Qwen Reader 的 `rd.max_in` 竟然是 4096，
        # 而 `inspect.signature` 明明写着 32768、`tokenizer.model_max_length` 是 131072。
        # ⇒ prompt 被 `truncation=True, max_length=rd.max_in` 在 4,096 处截断，
        # 5,120/32,768 两档的包被切掉一半、问句也在其中，acc 直接 0.0000。
        # 以前没有任何字段能看见这件事，所以它被当成"RULER 高档崩了"。
        # 现在：打印出来 + **强制改回协议值**（P4：Qwen 一律 32,768），并逐行记录。
        print('  [读者窗口不一致] 期望 max_in=%d，读者自称 %d ⇒ 强制改为 %d'
              '（P4：Qwen 窗 32,768；自训臂 4,096）' % (_rmi, _rd_declared, _rmi), flush=True)
        try:
            rd.max_in = int(_rmi)
        except Exception as _e:
            print('  [读者窗口] 强制失败 %s' % str(_e)[:60], flush=True)
    # 口径④的关键细节：自训臂的 ReaderC 用 `truncation=True, max_length=max_in-max_new`
    # **硬截断**输入，不是位置外推。⇒ budget 高于读者窗口时，读者实际只看到前
    # (max_in - max_new) 个 token，5120 与 32768 两档对自训臂会退化成同一档。
    # 必须逐行记 reader_in_tok、逐格记 budget_effective，否则会被误读成"外推能力"。
    _rd_new = int(getattr(rd, 'max_new', 24) or 24)
    _rd_in_cap = max(8, _rd_max_in - _rd_new)

    _SUF = ('_S%dof%d' % (_sh_i, _sh_n)) if _sh_n > 1 else ''

    def _outpath(b):
        if args.out and '{budget}' in str(args.out):
            p0 = str(args.out).replace('{budget}', str(b))
        elif args.out and len(_budgets) == 1:
            p0 = args.out
        else:
            p0 = os.path.join(RES, 'F_%s_%s_W%d.json' % (args.method, args.exam, b))
        # （永久防重）：若调用方传来的名字**已经带了** _S<i>ofN，就不要再追一次。
        # 历史上这个位置产出过 `..._S0of4_S0of4.json`：内容对、名字错 ⇒
        # runner 的 `[ -s "$OUT" ]` 永远不中 ⇒ `rc=0-nofile` ⇒ 900s 后重跑 ⇒ 空烧 GPU。
        # 不管哪一版 runner 调用这里，都不会再双后缀（.py 每任务 exec，不需重启）。
        if _SUF and p0.endswith('.json') and not p0[:-5].endswith(_SUF):
            p0 = p0[:-5] + _SUF + '.json'
        return p0

    # 逐档续传：每档各自输出文件里已完成的 qid
    _done_by_b = {}
    for b in _budgets:
        _db = {}
        if getattr(args, 'resume', False):
            _p0 = _outpath(b)
            if os.path.exists(_p0):
                try:
                    for _r in (json.load(open(_p0)).get('rows') or []):
                        if _r.get('qid') is not None:
                            _db[_r['qid']] = _r
                except Exception as _e:
                    print('  [resume] %s 读取失败 %s' % (os.path.basename(_p0), str(_e)[:70]), flush=True)
        _done_by_b[b] = _db
    if any(_done_by_b.values()):
        print('  [resume] 各档已有 ' + ' '.join('%d:%d' % (b, len(_done_by_b[b])) for b in _budgets), flush=True)

    rows_by_b = {b: [] for b in _budgets}
    _gi = {}
    t0 = time.time()
    print(' 生成矩阵 %s × %s  N=%d｜库=全长(cap %s)｜预算档 %s｜reader=%s(max_in=%d)'
          % (args.exam, args.method, len(items),
             (str(args.max_ctx) if getattr(args, 'lib_full', False) else 'no'),
             _budgets, _rk, _rd_max_in), flush=True)

    for i, it in enumerate(items):
        if _sh_n > 1 and (i % _sh_n) != _sh_i:
            continue
        if all(it['qid'] in _done_by_b[b] for b in _budgets):
            continue
        ctx = tk.encode(it['ctx'])[:args.max_ctx]
        q = tk.encode(it['q'])
        if len(ctx) < 64 or not q:
            continue
        try:
            if hasattr(meth, 'set_cache_key'):
                meth.set_cache_key('%s_%s' % (args.exam, it['qid']))
            _t1 = time.perf_counter()
            st, _built = _get_state(meth, _ctx_key(args.method, args.max_ctx, ctx), ctx, args.lib_cache)
            _t2 = time.perf_counter()
            ret, info = meth.query(st, q, None)
            _t3 = time.perf_counter()
            # 2026-11-16 口径修正
            # `ms_qry` 记的是**建库后第一次查询**，因此把一次性成本也算进去了
            # v10 首次查询要 `build_graph()` —— 2 张 CUDA 图捕获 + torch.compile + 3 次预热
            # ≈ 500 ms。∞Bench 每题一道新库 ⇒ 每查都吃这 500 ms，于是 ms_graph 中位 536 ms，
            # 而稳态重放（论文报的 0.242 ms）根本见不到。
            # 现在**额外量一次热查询**：库已建、图已捕获，第二次 `query()` 这才是
            # 论文"单查询延迟"该用的数。两次结果完全相同（打分是确定性的），
            # 丢弃第二次的结果、只取它的时间。
            _tw0 = time.perf_counter()
            try:
                meth.query(st, q, None)
            except Exception:
                pass
            _tw1 = time.perf_counter()
            _ms_qry_warm = (_tw1 - _tw0) * 1000.0
            # 切片有一侧之分：rank 序返回用前缀（ret[:b]），"取文档末尾 b 个 token"的
            # 打包控制（trunc_last）必须用后缀 ret[-b:]。修前一律 ret[:b]，于是
            # trunc_last 实际取的是"最后 budget 段里的开头 b 个"——两者都不是它该测的东西。
            # ：selection / order / slice 三变量只准动一个。
            _slice = getattr(meth, 'SLICE', 'prefix')
            ret = list(ret)
            ret = ret[-_maxb:] if _slice == 'tail' else ret[:_maxb]
            _lib_tok = len(ctx)            # 库长（建库前 token 数），审计「预算到底有没有生效」的依据
            # 每题算一次 prompt 固定开销（模板+问句+答题提示），用于把包裁到「问句放得下」
            _over = _PROMPT_OVERHEAD(getattr(rd, 'ntok', None), it['q']) if _rd_max_in else 0
            _ms_idx = (_t2 - _t1) * 1000.0
            _ms_qry = (_t3 - _t2) * 1000.0
            # 本方法是否"打包由预算决定"。为真则每档用本档预算重新装包；
            # 否则维持旧行为（查一次宽包、各档切前缀），对不读预算的方法是等价的。
            _QBUDS = bool(getattr(meth, 'QUERY_BUDGET', False))
            for b in _budgets:
                if it['qid'] in _done_by_b[b]:
                    continue
                _ret_b = ret[-b:] if _slice == 'tail' else ret[:b]
                if _QBUDS:
                    # 核心：按**本档预算**重新打包，绝不能拿最宽包的前缀冒充。
                    # 512 档（2 段）走 _pack_hybrid、宽档走 _pack_contig，两者是不同打包器；
                    # 论文 .5 实测这两种构造在 RULER 上差 15.3 点。
                    # 建库不重做（state 与预算无关），所以成本只是再一次 pack。
                    _tq = time.perf_counter()
                    try:
                        _rb, _ib = meth.query(st, q, None, budget=b)
                        _ret_b = list(_rb)
                        _ret_b = _ret_b[-b:] if _slice == 'tail' else _ret_b[:b]
                        _ms_qry = (time.perf_counter() - _tq) * 1000.0
                        _twq = time.perf_counter()
                        try:
                            meth.query(st, q, None, budget=b)     # 同档热查询（延迟口径）
                        except Exception:
                            pass
                        _ms_qry_warm = (time.perf_counter() - _twq) * 1000.0
                        info = _ib
                    except TypeError:
                        pass          # 方法不收 budget ⇒ 沿用旧口径
                # 2026-11-15 第三个接线级 bug
                # `Reader.answer` 里是 `truncation=True, max_length=self.max_in`，默认
                # `truncation_side='right'` —— 也就是**从尾部切**。而 prompt 的结构是
                # `Context:<包>\n\nQuestion: <问>\n\nAnswer concisely:`，问句在**末尾**。
                # ⇒ 只要 `包长 + 模板 + 问句 > max_in`，被切掉的正好是**问句和答题提示**，
                # 读者拿到的是一段没有问题的上下文，于是续写而不是作答。
                # ∞Bench 32,768 档（ctx 33,484）与 RULER 32,768 档（ctx 34,123）双双掉到
                # 0.09 / 0.23 就是这个原因，**不是"稀释"、也不是"位置编码顶格"**。
                # 修法：把包裁到「问题一定放得下」的长度，并逐行记录真实 prompt 长度。
                # 单位必须统一
                # 上一版用 `len(_ret_b)`（**GPT-2** token）去比 `_rd_max_in`（**读者**窗口），
                # 两个量纲不同。RULER/∞Bench 这种随机词表文本，Qwen 分词比 GPT-2 多出 60%+，
                # 于是"裁到 32,701 个 GPT-2 token"实际是 5 万多 Qwen token，照样被读者截断。
                # 现在改成在**读者 token 空间**里迭代：量一次、按比例裁、再量，最多 4 轮。
                _ctx_txt = tk.decode(_ret_b) if _ret_b else ''
                _ctx_rd = rd.ntok(_ctx_txt) if _ret_b else 0
                if _rd_max_in:
                    # 再留 3% 余量：实测按 100% 留 room 仍有 1–2/1300 题顶到窗口（），
                    # 因为 `_over` 是估计值、且不同题的问句长度有波动。留 3% 后余量约 1,000 token。
                    _room = max(64, int((_rd_max_in - _rd_new - _over) * 0.97))
                    _guard = 0
                    while _ret_b and _ctx_rd > _room and _guard < 4:
                        _guard += 1
                        _keep = max(64, int(len(_ret_b) * _room / float(_ctx_rd) * 0.97))
                        if _keep >= len(_ret_b):
                            _keep = len(_ret_b) - 1
                        _ret_b = _ret_b[-_keep:] if _slice == 'tail' else _ret_b[:_keep]
                        _ctx_txt = tk.decode(_ret_b) if _ret_b else ''
                        _ctx_rd = rd.ntok(_ctx_txt) if _ret_b else 0
                if getattr(args, 'ctx_empty', False):
                    _ret_b = []
                    _ctx_txt = ''
                    _ctx_rd = 0
                _ans, _gi = rd.answer([(_ctx_txt, it['q'])], bs=1)
                _a = (((_ans or ['']) or [''])[0] or '').strip()
                _n_in = (_gi or {}).get('n_in_tok')
                # 以"我们自己量到的读者 token 数 + 固定开销"为准；`n_in_tok` 只作旁证。
                _prompt_tok = (_ctx_rd + _over) if _ret_b else (_n_in or 0)
                _truncated = bool(_rd_max_in and (
                    _prompt_tok >= _rd_max_in or (_n_in and _n_in >= _rd_max_in)))
                if _truncated:
                    print('   [读者截断告警] %s B%d prompt_tok=%s ≥ max_in=%d ⇒ 问句被切，'
                          '本格数据不可用（应已被 _capb 兜住，若出现即接线回退）'
                          % (it['qid'], b, _prompt_tok, _rd_max_in), flush=True)
                try:
                    # 无 reader plane：返回包是否含金标答案（纯检索侧指标）。
                    _cov = False
                    try:
                        _gl = str(it.get('ans') or '')
                        if _gl and _ctx_txt:
                            _cn = M.norm(_ctx_txt)
                            for _g in _gl.split('|'):
                                _gn = M.norm(_g)
                                if _gn and len(_gn) >= 2 and _gn in _cn:
                                    _cov = True
                                    break
                    except Exception:
                        _cov = False
                    # P3 对称截断：金标也截到读者同一上限，再算四个判据
                    _gc = int(getattr(rd, 'max_new', 64) or 64)
                    try:
                        _gold = rd.tok.decode(rd.tok.encode(' ' + str(it['ans']))[:_gc])
                    except Exception:
                        _gold = it['ans']
                    rows_by_b[b].append({
                        'qid': it['qid'], 'subset': it['subset'], 'budget': b,
                        'pred': _a[:120], 'gold': it['ans'][:120],
                        'gold_trunc': _gold[:120],
                        'gold_trunc_tok': len(rd.tok.encode(_gold)),
                        'acc_a1': bool(M.a1_token(_gold, _a)),
                        'acc_strict': bool(M.a1_strict(_gold, _a)),
                        'acc_any': bool(M.a1_any(_gold, _a)),
                        'exact': bool(M.norm(_a) and M.norm(_a) == M.norm(_gold)),
                        'acc_cov': bool(_cov),
                        # 补记严格判据，与 cov 板主指标同式（无阈值、不用分词器）。
                        # 只新增一列，不动 acc_a1/acc_any/acc_strict/acc_cov 的任何判定。
                        'cover_strict': M.cover_strict(it.get('ans'), _ctx_txt),
                        'ret_tok': len(_ret_b), 'ctx_tok': rd.ntok(_ctx_txt),
                        'lib_tok': _lib_tok, 'slice': _slice,
                        'prompt_tok': _prompt_tok, 'n_in_tok_raw': _n_in,
                        'ctx_reader_tok': _ctx_rd, 'reader_truncated': _truncated,
                        # 读者**实际看到**多少 token（<= reader_in_cap），与 ret_tok 不同
                        'reader_in_tok': min(len(_ret_b), _rd_in_cap),
                        'ans_tok': rd.ntok(it['ans']),
                        'kind': (info or {}).get('type') or (info or {}).get('kind') or '',
                        'built': _built,
                        'ms_prep': float((info or {}).get('ms_prep') or 0.0),
                        'ms_graph': float((info or {}).get('ms_graph') or 0.0),
                        'q_encoded': int((info or {}).get('q_encoded')
                                         if (info or {}).get('q_encoded') is not None else -1),
                        'ms_idx': round(_ms_idx, 2), 'ms_qry': round(_ms_qry, 2),
                        # ms_qry = 首次查询（含建图捕获，只用于诊断）
                        # ms_qry_warm = 热查询（= 论文"单查询延迟"口径）
                        'ms_qry_warm': round(_ms_qry_warm, 3),
                    })
                except Exception as e:
                    print('  打分失败 %s' % str(e)[:80], flush=True)
        except Exception as e:
            print('  [%d] 单题失败 %s: %s' % (i, type(e).__name__, str(e)[:100]), flush=True)
        if (i + 1) % 25 == 0:
            print('  [%d/%d] %.0fs｜各档已有 %s'
                  % (i + 1, len(items), time.time() - t0,
                     ' '.join('%d:%d' % (b, len(rows_by_b[b])) for b in _budgets)), flush=True)

    # ---- 逐档汇总落盘 ----
    def _p(vals, q):
        if not vals:
            return None
        v = sorted(vals)
        k = max(0, min(len(v) - 1, int(round(q * (len(v) - 1)))))
        return round(v[k], 2)

    _par = 0
    try:
        import subprocess as _sp
        _par = int(_sp.run(['pgrep', '-c', '-f', 'lib65_genrun'],
                           capture_output=True, text=True).stdout.strip() or 0)
    except Exception:
        _par = -1
    _rdname = 'Qwen2.5-3B-Instruct'
    if getattr(args, 'reader_path', None):
        _full = str(args.reader_path).upper()
        for _tag in ('14B', '7B', '3B'):
            if _tag in _full:
                _rdname = 'Qwen2.5-%s%s' % (_tag, '-FP16' if 'FP16' in _full else '')
                break
        else:
            _rdname = os.path.basename(str(args.reader_path).rstrip('/'))
    elif _rk in ('cgpt', 'chet'):
        _rdname = 'c-%s(124M)' % ('gpt' if _rk == 'cgpt' else 'het')

    for b in _budgets:
        rows = rows_by_b[b]
        _n_new = len(rows)
        _done = _done_by_b[b]
        if _done:
            _all = dict(_done)
            for _r in rows:
                _all[_r['qid']] = _r
            _order = [it['qid'] for it in items]
            rows = [_all[q] for q in _order if q in _all]
            print('  [B%d] 补跑合并：原有 %d + 本次 %d → 题集内 %d 行（题集 %d 题）'
                  % (b, len(_done), _n_new, len(rows), len(items)), flush=True)
        n = max(1, len(rows))
        agg = {
            'N': len(rows),
            'acc': round(sum(r['acc_a1'] for r in rows) / n, 4),
            'acc_strict': round(sum(r['acc_strict'] for r in rows) / n, 4),
            'acc_any': round(sum(r['acc_any'] for r in rows) / n, 4),
            'acc_cov': round(sum(1 for r in rows if r.get('acc_cov')) / n, 4),
            'exact': round(sum(r['exact'] for r in rows) / n, 4),
            'ret_tok': round(sum(r['ret_tok'] for r in rows) / n, 1),
            'ctx_tok': round(sum(r['ctx_tok'] for r in rows) / n, 1),
            'lib_tok': round(sum(r.get('lib_tok') or 0 for r in rows) / n, 1),
            'ans_tok': round(sum(r['ans_tok'] for r in rows) / n, 2),
            'pollution': round(sum(r['ctx_tok'] for r in rows) /
                               max(1e-9, sum(r['ans_tok'] for r in rows)), 2),
        }
        # 接线自检：预算档必须**真的**改变返回量。
        # 期望 ret_tok ≈ min(预算, 库长)。若最大档的 ret_tok 远低于 min(预算, 库长)，
        # 说明方法内部有写死上限（旧 bge 的 budget=1600、rerank 的 K=30、BM25 的 n=5），
        # 那一行的四档其实是同一个条件 —— 这种格子不许静默落盘。
        # 读者侧截断自检：prompt 一旦 ≥ 读者窗口就是坏格
        _pt = [r.get('prompt_tok') for r in rows if r.get('prompt_tok')]
        _ntr = sum(1 for r in rows if r.get('reader_truncated'))
        _cr = [r.get('ctx_reader_tok') for r in rows if r.get('ctx_reader_tok')]
        agg['ctx_reader_tok_mean'] = round(sum(_cr) / len(_cr), 1) if _cr else None
        agg['prompt_tok_max'] = max(_pt) if _pt else None
        agg['prompt_tok_mean'] = round(sum(_pt) / len(_pt), 1) if _pt else None
        agg['n_reader_truncated'] = _ntr
        agg['reader_input_ok'] = bool(_ntr == 0)
        if _ntr:
            print('  [读者截断告警] B%d：%d/%d 题的 prompt 顶到读者窗口 ⇒ 问句被截，'
                  '本格不可用于论文' % (b, _ntr, len(rows)), flush=True)
        _libm = agg['lib_tok']
        _exp = min(float(b), _libm) if _libm else None
        agg['ret_expect_tok'] = round(_exp, 1) if _exp else None
        agg['budget_effective_ret'] = bool(_exp and agg['ret_tok'] >= 0.80 * _exp)
        if _exp and not agg['budget_effective_ret']:
            print('  [接线告警] B%d：ret_tok=%.1f 但 min(预算,库长)=%.1f（%.0f%%）⇒ '
                  '方法内部另有写死上限，本档没有真的施加预算'
                  % (b, agg['ret_tok'], _exp, 100.0 * agg['ret_tok'] / max(1e-9, _exp)), flush=True)

        for _key in ('ms_idx', 'ms_qry', 'ms_qry_warm', 'ms_prep', 'ms_graph'):
            _vs = [r.get(_key) for r in rows if r.get(_key) is not None and not r.get('topup')]
            if _vs:
                agg[_key + '_p50'] = _p(_vs, 0.50)
                agg[_key + '_p90'] = _p(_vs, 0.90)
                agg[_key + '_mean'] = round(sum(_vs) / len(_vs), 2)
        by_sub = {}
        for r in rows:
            by_sub.setdefault(r['subset'], []).append(r)
        per = {}
        for k, v in sorted(by_sub.items()):
            m = max(1, len(v))
            per[k] = {'N': len(v),
                      'acc': round(sum(x['acc_a1'] for x in v) / m, 4),
                      'ctx_tok': round(sum(x['ctx_tok'] for x in v) / m, 1)}
        out = {'exam': args.exam, 'method': args.method, 'reader': _rdname,
               'reader_path': getattr(args, 'reader_path', None),
               'N': agg['N'], 'metrics': agg, 'per_subset': per,
               'k_seg': args.k_seg, 'max_ctx': args.max_ctx,
               # 库口径声明（论文必须能溯源「这格的库有多长、是否截断」）
               'lib_full': bool(getattr(args, 'lib_full', False)),
               # 2026-11-16 返回侧配置指纹
               # 这轮反复踩到"同一格被不同配置重跑过、档案里看不出来"
               # 用 G_v10AD_*（auto）、.11/Table 13-14 用 F_v10_*（R=1）就是同一件事。
               # 所以每一格必须自带配置指纹，任何人读档都能判断这张表是哪个配置产出的。
               'cfg': {k: os.environ.get(k, d) for k, d in (
                   # 根因修复：这组默认值必须等于**交付口径**。
                   # 原来写的是冻结前的旧值 ('1','0','0')，而 lib65_v10.py 的运行时默认
                   # 已是 ('auto','1','0')，于是当 runner 只注入了 V10_TINY_SCATTER=1
                   # （未注入 RADIUS/DOCORDER）时：**算的是交付口径，记的却是旧口径**，
                   # 一批真 v10 结果被标成 ('1','0','1')，被门禁当成消融拦下/隔离。
                   # 指纹的意义是"自证"，默认值必须与交付口径一致，否则就是伪证。
                   ('V10_RADIUS', 'auto'), ('V10_PACK', 'contig'), ('V10_ORDER', 'best_first'),
                   ('V10_TINY_SCATTER', '1'), ('V10_FILL', '0'), ('V10_DOCORDER', '1'),
                   ('V10_SVD_ADAPT', '0'), ('V10_ADJ_TAU', '0.155'),
                   # 打包预算必须进指纹
                   # 四档一次跑时 V10_BUDGET = 最大档，于是窄档拿到的是"最宽包的前缀"；
                   # 而客户端要一个 512 token 包时，装包是按 512 做的 —— 两者在 RULER 上差 15.3 点。
                   # 所以每格必须自报"包是按哪个预算装出来的"，门禁才能判断它是不是交付口径。
                   ('V10_BUDGET', ''),
                   # （2026-11-18）：词法参数也必须进指纹。
                   # Table 14 的 † 格 = bm25 @ k1=0.9/b=0.4，通过 --setenv 注入；但旧 cfg 只记 V10_*，
                   # 于是 F_bm25_a9b4_* 这类文件在档案里**无法自证用了哪套参数** ——
                   # 而论文的规则是"无法从具名文件重导的数字不算测量"。故显式记录。
                   ('BM25_K1', '1.5'), ('BM25_B', '0.75'),
                   # 其余会改变结果的旋钮同样必须进指纹，否则无法自证是哪一版 v10 跑的。
                   # 默认值与 lib65_v10.py / v9max_graph.py 内部默认保持一致。
                   ('V10_FIVE', '0'), ('V10_ANCHORS', '0'), ('V10_TYPEK', '200'),
                   ('V10_TYPED_FORCE', '0'), ('V10_PACKK', '64'))},
               'cfg_code_md5': _V10_CODE_MD5,
               # 本轮 --setenv 的原始键值对（任何消融开关都能溯源）
               'setenv': list(getattr(args, 'setenv', None) or []),
               'tok_mode': X.tok_mode(),
               # v10 的建库编码器留痕（必须与读者一致）
               'enc_model': getattr(meth, 'enc_model', None),
               'enc_hidden': getattr(meth, 'enc_hidden', None),
               'enc_layer': getattr(meth, 'enc_layer', None),
               # （四档合并）：必须记**该格自己的档**，不能记进程的 V10_BUDGET。
               # 依据：ret 在 line465 先截到 _maxb、再逐档切 ret[:b]；
               # 那么 ret_full[:_maxb][:b] 恒等于 ret_full[:b] ⇒ 交付给客户端的
               # 就是 b-token 包，不论合并与否。所以逐格记 b 才是真话；
               # 另 v10（_QBUDS=True）会按档重新装包，也是 b。
               'pack_budget': int(b),
               'pack_prefix': False,
               'lib_cap': int(getattr(args, 'lib_cap', 0) or 0),
               'budget': b, 'budgets': _budgets,
               # 读者窗口声明（口径④）：外推档必须能从文件里一眼看出
               'reader_kind': _rk, 'reader_max_in': _rd_max_in,
               'reader_in_cap': _rd_in_cap,
               'budget_effective': int(min(b, _rd_in_cap)),
               'budget_exceeds_reader': bool(b > _rd_max_in),
               'budget_over_truncation': bool(b > _rd_in_cap),
               'single_tenant': (_par == 1), 'par_genrun': _par,
               'machine': (os.uname().nodename if hasattr(os, 'uname') else 'unknown'),
               'n_build': N_BUILD, 'lib_cache_cap': args.lib_cache,
               'resumed': bool(_done), 'n_resumed': len(_done), 'n_topup': _n_new if _done else 0,
               'ts': time.strftime('%Y-%m-%d %H:%M:%S'), 'gen_info': (_gi if _budgets else None),
               'acc_by_qid': {r['qid']: bool(r['acc_a1'] or r['acc_any']) for r in rows},
               'rows': rows}
        p = _outpath(b)
        # 根因修复（2026-11-15）：**0 行的格绝不落盘**。
        # 一次失败运行（例如数据缺失导致 load_items 返回空）会写出 N=0 的空文件，
        # 而同步/合并只认文件存在，于是空文件覆盖了真实数据（musique v10 的 2,417 行就是这样丢的）。
        if len(rows) == 0:
            print('  [B%d] 0 行，**不落盘**（避免空文件覆盖已有真实数据）：%s' % (b, p), flush=True)
            continue
        json.dump(out, open(p, 'w'), ensure_ascii=False, indent=1)
        print('\n== %s × %s × B%d（%s 读%s）=='
              % (args.exam, args.method, b, _rdname,
                 '｜超读者窗口（%d）：实际只读前 %d token' % (_rd_max_in, _rd_in_cap) if b > _rd_max_in else ''))
        print('  N=%d 准确率=%.4f strict=%.4f any=%.4f 精确=%.4f｜检索 %d tok｜上下文 %d tok｜污染 %.1f×'
              % (agg['N'], agg['acc'], agg['acc_strict'], agg['acc_any'], agg['exact'],
                 agg['ret_tok'], agg['ctx_tok'], agg['pollution']))
        print('  已存 %s' % p)


if __name__ == '__main__':
    main()
