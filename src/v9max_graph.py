#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v9max_graph.py —— V9-max 的 CUDA Graph 版本（目标 <1ms）

关键：把 query 的所有中间张量做成【固定形状静态缓冲】，
      捕获一次图，之后每查只做 copy_ + replay（1 次 kernel 启动）
固定化处理：
  · 查询词上限定为 MAXUNIQ=32（不足补 -1）
  · 窗口数固定 MAXWIN=8（不足复制最后一个）
  · MaxSim 只在前 KPOOL=384 个池内候选上做（形状固定）
"""
import math
import os
import numpy as np
import torch
from v9max_final import V9Max, INSTR, TOP10, K2

MAXUNIQ = 32


def _topk_clamp_n(x, k, n):
    """★小库安全的 topk：k > len(x) 时尾部补 -1e18 再取，索引 clamp 到 [0, n-1]。
    返回长度恒为 k 的长整型索引张量（保持 b_ord 等静态缓冲的形状不变）。"""
    import torch as _t
    m = int(x.numel())
    if m >= k:
        return _t.topk(x, k).indices
    pad = _t.full((k - m,), float('-inf'), dtype=x.dtype, device=x.device)
    return _t.topk(_t.cat([x, pad], 0), k).indices.clamp(max=max(0, n - 1))
MAXWIN = 8
KPOOL = int(os.environ.get('V10_KPOOL', '512'))   # MaxSim 池上限
KLEX = int(os.environ.get('V10_KLEX', '200'))     # 词法候选扩张条数
K2E = int(os.environ.get('V10_K2', '100'))        # 语义候选条数
#  ★原 384 会把 FiQA 池(≈496)截掉 112 个候选；现可调（V10_KPOOL）


class V9MaxGraph(V9Max):
    def __init__(self, texts, **kw):
        kw.setdefault('use_maxsim', True)
        super().__init__(texts, **kw)
        N, dev = self.N, self.dev
        self.SEGT_h = self.SEG.t().contiguous()      # half 版，供 half@half 候选打分
        # ---- 静态输入缓冲 ----
        self.b_qv = torch.zeros(MAXWIN, self.H, dtype=torch.float16, device=dev)
        self.b_A = torch.zeros(1 + MAXWIN, MAXUNIQ, device=dev)
        self.b_qsv = torch.zeros(MAXWIN, 128, device=dev)
        self.b_qb = torch.zeros(MAXWIN, 128, dtype=torch.uint8, device=dev)   # ★打包位图 128 B（1024 位）
        self.b_qb16 = torch.zeros(MAXWIN, 1024, dtype=torch.float16, device=dev)  # 大库用：图外解包
        if os.environ.get('V10_A9', '1') == '1':   # ★A9：qv 与布隆位拼块（读环境，避免初始化顺序依赖）
            self.b_qvblk = torch.zeros(MAXWIN, self.H + 1024, dtype=torch.float16, device=dev)
            self.b_qv = self.b_qvblk[:, :self.H]
            self.b_qb16 = self.b_qvblk[:, self.H:]
        self.b_qtokv = torch.zeros(16, 64, dtype=torch.float16, device=dev)
        self.b_nwin = torch.zeros(1, dtype=torch.long, device=dev)
        # ---- 静态中间缓冲 ----
        self.b_CON = torch.zeros(MAXUNIQ, N, device=dev)
        self.b_out = torch.zeros(N, device=dev)
        self._graph = None
        # ★五表通道：外部候选（token 位置表查出）经静态 bool 缓冲注入候选池
        self.b_extra = torch.zeros(N, dtype=torch.bool, device=dev)
        # ★A1B：一次性 flat scatter 的静态缓冲（仅在开启时分配，避免白占 24MB 显存）
        self.MAXFLAT = 2_000_000
        self.b_ci = self.b_cv = None
        # ★★通道并行（10-29 06:33 设计原话「一次相乘直接出结果…双布隆一样，甚至这两个表拼在一起」）：
        #   签名/双布隆/SVD 三张表**沿 K 维拼成一条宽矩阵**，查询也沿 K 维拼，
        #   一次 GEMM 出全部 dense 通道。**MAC 与分开做完全相等**（无零填充、无块对角）。
        #   注意：早前失败的"通道并行"是块对角零填充（16 行 × 640 维 ⇒ MAC 翻倍），与本方案不同。
        self.A1 = os.environ.get('V10_A1', '1') == '1'   # A1: 灌入期预算 BM25 权重
        self.A1B = os.environ.get('V10_A1B', '0') == '1'  # A1B: 32 次 → 1 次 flat index_copy_
        self.A4 = os.environ.get('V10_A4', '0') == '1'    # A4: _fill_tids 全向量化
        self.A5 = os.environ.get('V10_A5', '0') == '1'    # A5: P512 投影走 fp16 tensor core
        # ★DCH（稠密候选通道集）：
        #   'full' = 签名512 + 双布隆1024 + SVD128 三路都做候选（现状）
        #   'sig'  = 只用 512 签名做候选（blm/svd **不参与融合**，只当候选生成器；
        #            其候选贡献已由 ONEG 合并实验测得与签名冗余）→ 稠密代价 1664→512 维
        #   'sigsvd' = 签名512 + SVD128（640 维，丢掉双布隆候选行）
        #   'sigblm' = 签名512 + 双布隆1024（1536 维）
        self.DCH = os.environ.get('V10_DCH', 'sig')
        # ★稠密候选矩阵与查询切片顺序：在 build_graph 里惰性构建（此时 M_ONE 才存在）
        self.M_D = None; self.QS = None
        self.A2 = os.environ.get('V10_A2', '1') == '1'   # A2: conf 只取 argmax 段（不再算满 [32,N]）
        self.P2 = os.environ.get('V10_P2', '1') == '1'   # P2: pack 用 topk 取代 argsort
        self.A6 = os.environ.get('V10_A6', '1') == '1'   # A6: 布隆位解包改 GPU 位运算（去掉 .cpu() 同步）
        self.A3 = os.environ.get('V10_A3', '1') == '1'   # A3: MaxSim 池 id 用静态 cat 取代 topk([N])
        self.A7 = os.environ.get('V10_A7', '1') == '1'   # A7: _load 精简（内联 fill_tids / b_A 一次 H2D / 脏标记）
        self.A8 = os.environ.get('V10_A8', '1') == '1'   # A8: 布隆位向量由 prep 直接给 fp16，_load 一次拷贝
        # ★P3 自适应：把 pack 的 top-200 移进图内，省的是 CPU 提交、花的是同一份 GPU topk。
        #   实测 total：N=3.6k **+3.9µs（更差）**；N=5.2k **−14.5**；N=57.6k **−65.0**。
        _p3 = os.environ.get('V10_P3', 'auto').lower()
        self.P3 = True if _p3 == 'auto' else (_p3 in ('1', 'on', 'true'))   # ★CMP 之后 topk 被编译，小库也净赚
        self.T1 = os.environ.get('V10_T1', '1') == '1'   # T1: svd2 只算池 + top_lex 从 ti 末行免费取（**精确**）
        # ★T1S：tlex/tk2 用 sorted=False（省 radixSort）。**会改变第 k 名平手的取舍**，
        #   实测 nfc nDCG −0.0005、 +0.0030 ⇒ 按「逐项不得下降」默认关。
        self.T1S = os.environ.get('V10_T1S', '0') == '1'
        # ★T5：词法 topk 与语义 topk 合并为一次调用（要求 T1 开）。省一次 ~18µs 的 topk。
        self.T5 = os.environ.get('V10_T5', '1') == '1' and self.T1
        self.T5S = os.environ.get('V10_T5S', '0') == '1'
        # ★MG：把 sims(8 行) 与 sem2(1 行) 合并成一次 GEMM（全库稠密读从两遍降到一遍）。
        #   前提：top_lex 由 sc_full 单独取 top-10 即可（不依赖 sims），于是 v512→sem2 能提前。
        #   小库上多出的那次 topk 不划算，故按 N 自适应（与稠密读成本 ∝ N 同源）。
        _mg = os.environ.get('V10_MG', 'auto').lower()
        self.MG = ((False) if _mg == 'auto' else (_mg in ('1', 'on', 'true')))   # 实测更慢且掉质量 ⇒ 默认关
        # ★CMP2：把图内的 _con_fill_g 也交给 torch.compile 融合（它有 ~12 个网格算子没被 _step_body 覆盖）
        self.CMP2 = os.environ.get('V10_CMP2', '1') == '1'
        # ★A1C：把 ≤32 次 index_copy_ 压成「常数次 numpy + 1 次 GPU scatter」。
        #   注意：早前 A1B 失败是因为**逐词**做了 32 次 numpy 切片（每次 ~3µs ⇒ ~96µs），
        #   不是 H2D 本身。这里用 np.repeat 把 op 次数做成与词数无关。
        self.A1C = os.environ.get('V10_A1C', '0') == '1'
        # ★A1D：与 A1C 目标相同，但用**预分配 pinned 缓冲**（numpy 就地写 → 真异步 H2D），
        #   避开 A1C 的 `torch.from_numpy(x).copy_(non_blocking=True)` 走页内存同步暂存的问题。
        self.A1D = os.environ.get('V10_A1D', '0') == '1'
        self.A9 = os.environ.get('V10_A9', '1') == '1'   # A9: _load 只做 4 次拷贝（prep 预补位+拼块）
        # ★F1：五表通道开关。关闭时**不捕获**「_only5 / _minc / 五表降级」这一段
        #   （当 b_extra 恒空时它是纯死代码：一次 [N] 的 min + 3 次 where）。实测的三考试都不用五表注入。
        self.FIVE = os.environ.get('V10_FIVE', '0') == '1'
        # ★F2：把 Z 与 mix 折叠，省掉 torch.full_like 与 stack 后的 where（数值等价）
        self.F2 = os.environ.get('V10_F2', '1') == '1'
        # ★G2：把 _con_fill 搬进 CUDA 图（词法矩阵 CON 在图内用定长网格 + searchsorted 生成）
        self.G2 = os.environ.get('V10_G2', 'auto') != '0'   # 默认开（TOTMAX 随 N 定标，超预算自动回落）
        # ★G3：`_load` 的 4 次拷贝改为「一个 pinned 连续块 + 图内一次 H2D」⇒ _load 只剩 Python
        self.G3 = (os.environ.get('V10_G3', '1') == '1' and self.G2)   # G3 依赖 G2（共用 _con_fill_g）
        # ★CMP：把 _step 交给 torch.compile（Inductor/Triton）编译，让 elementwise 链被融合成更少的 kernel。
        #   这是 torch 层面唯一能真正**降低 kernel 个数**的手段（其余合并只减数据量、不减发射数）。
        self.CMP = os.environ.get('V10_CMP', '1') == '1'
        # ★LAMF：λ 固定 0.5（不用"查询词在词法 top-1 段的覆盖率"做代理）。
        #   实测 nfc：固定 0.5 → nDCG 0.3244 / R@100 0.2778 / MRR 0.5406，
        #   全面优于自适应代理的 0.3168 / 0.2674 / 0.5277 ⇒ 该代理是负向的，且还要 ~7 个 kernel。
        self.LAMF = os.environ.get('V10_LAMF', '0') == '1'
        self.MAXFLAT = 262144
        self._pin_i = self._pin_v = self._pin_i_np = self._pin_v_np = None
        self._pre_ar = None
        self.T4 = os.environ.get('V10_T4', '0') == '1'
        # ★TOP1（design note §93.5）：把两次全库 topk 合并成一次。topk 的成本**只由 N 决定**
        #   （行数 1 与 19 同价、k 从 10 到 200 同价），故省掉一次调用即可省掉一个 ~23µs(小库)/~65µs(FiQA) 的常数。
        self.TOP1 = os.environ.get('V10_TOP1', '0') == '1'   # TOP1: 两次全库 topk 合并为一次
        # ★PACKK：pack 只需十来个段就能装满 budget=1280，图内 topk 的 k 直接决定这次全库 topk 的开销
        #   budget=1280 时只需极少段（实测三考试段均 ~350 token ⇒ 4 段即可装满），
        #   但从 200 降到 64 仍留 16× 余量，兼顾「短段语料不装不满」与「图内 topk 的 k 成本」。
        self.PACKK = int(os.environ.get('V10_PACKK', '64'))
        #   ★POPK：pack 顺序改在池源空间取（混有重复段），故 k 提到 64 以吸收重复（只需 ~4 个不同段即可装满）
        self.POPK = os.environ.get('V10_POPK', '1') == '1'
        self.b_pidsrc = None
        self.b_ord = torch.zeros(self.PACKK, dtype=torch.long, device=dev) if self.P3 else None
        self._extra_dirty = False; self._qtok_dirty = False
        # ★A6：MSB-first 移位矩阵（np.unpackbits 默认 bitorder='big'）
        self.bit_sh = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8, device=dev)
        # ★自适应（实测标度曲线 gemm_scale.log）：K=1664 稠密 GEMM 在 N≲2 万时是发射延迟主导
        #   （0.010~0.041ms，与 N 几乎无关），超过 2 万转为带宽主导（=950GB/s 线性）。
        #   实测：N=3.6k 合并 **+0.042ms（更慢）**；N=57.6k 合并 **−0.024ms（更快）**；质量三考试完全一致。
        #   ⇒ 默认 auto：只在 N≥20000 合并，小库保持三条独立 GEMM。
        _m = os.environ.get('V10_ONEGMM', 'auto').lower()
        self.ONEG = (_m in ('1', 'on', 'true')) if _m not in ('auto',) else (N >= 20000)
        self.M_ONE = None; self.b_QONE = None
        self.P512_h = self.P512.half().contiguous()      # ★A5：fp16 投影矩阵（显存/带宽各半）
        if self.ONEG:
            self.K_SEM = int(self.SEG512_T.shape[0])
            self.K_BLM = int(self.BLM16.shape[1])
            self.K_SVD = int(self.SVT_T16.shape[0])
            self.K_ONE = self.K_SEM + self.K_BLM + self.K_SVD
            self.M_ONE = torch.cat([self.SEG512_T, self.BLM16.t(), self.SVT_T16], 0).contiguous()
            self.b_QONE = torch.zeros(MAXWIN, self.K_ONE, dtype=torch.float16, device=dev)
        # ★sem2 计算模式：2048fp32（原实现）/ 2048fp16 / 512fp16
        self.sem_mode = __import__('os').environ.get('V10_SEM', '512fp16')   # ★默认 512fp16：读 59MB 而非 472MB

    def _fill_tids(self, P):
        """把 tids 写成固定形状的 A 矩阵与 CON 索引（A4=1 时全向量化）"""
        if self.A4:
            return self._fill_tids_np(P)
        if self.A7:
            return self._fill_tids_flat(P)
        A = np.zeros((1 + MAXWIN, MAXUNIQ), np.float32)
        uniq = []
        umap = {}

        def add(t):
            if t is None: return -1
            if t not in umap:
                if len(uniq) >= MAXUNIQ: return -1
                umap[t] = len(uniq); uniq.append(t)
            return umap[t]

        for t in P['tids_full']:
            c = add(t)
            if c >= 0: A[0, c] = 1.0
        for k in range(MAXWIN):
            tw = P['tids_w'][min(k, len(P['tids_w']) - 1)]
            for t in tw:
                c = add(t)
                if c >= 0: A[1 + k, c] = 1.0
        return A, uniq

    @torch.no_grad()
    def _load(self, P):
        """把一次查询的输入拷进静态缓冲"""
        if self.G3 and P.get('host') is not None:
            # ★G3：把 prep 的 pinned 块 memcpy 进本 VM 的 pinned 缓冲（纯 CPU，~5µs），
            #   真正的 H2D 与后续计算都在图内 —— 于是 _load 里一个 GPU 算子都不发。
            self.pin_INP_np[:] = P['host'].numpy()
            uniq = P.get('uniq') or []
            n = len(uniq) if len(uniq) <= MAXUNIQ else MAXUNIQ
            self._pin_uniq_np[:] = self.V
            if n: self._pin_uniq_np[:n] = uniq
            crow = self.crow_np; tt = 0
            for _t in uniq[:n]: tt += int(crow[_t + 1] - crow[_t])
            self._tot = tt
            return uniq
        nwin = P.get('nwin') or min(int(P['qv'].shape[0]), MAXWIN)   # ★A8：prep 直接给，省 Python
        if self.A9 and P.get('in_qvb') is not None:
            # ★A9：一次拷贝吃掉 qv+布隆位（已补到 MAXWIN 行）⇒ 不再有 padding / unpack / 分支
            self.b_qvblk.copy_(P['in_qvb'])
            self.b_qsv.copy_(P['in_qs'])
            if P.get('in_qt') is not None:
                self.b_qtokv.copy_(P['in_qt'])
            if not self._extra_dirty and not P.get('extra_segs'):
                pass
            else:
                self.b_extra.zero_(); self._extra_dirty = False
            _ex = P.get('extra_segs')
            if _ex is not None and len(_ex) > 0:
                _ei = torch.as_tensor(_ex, dtype=torch.long, device=self.dev)
                _ei = _ei[(_ei >= 0) & (_ei < self.N)]
                if _ei.numel() > 0:
                    self.b_extra.index_fill_(0, _ei, True); self._extra_dirty = True
            A, uniq = self._fill_tids(P)
            self.b_A.copy_(torch.from_numpy(A), non_blocking=True)
            if self.G2:
                # ★整块写 pinned（哨兵填满）⇒ 一次 H2D，不再 fill_ + 第二次 copy_
                crow = self.crow_np          # ★修：G3=0 时这条分支外没有 crow（原来只在 G3 分支里定义）
                n = len(uniq) if len(uniq) <= MAXUNIQ else MAXUNIQ
                self._pin_uniq_np[:] = self.V
                if n: self._pin_uniq_np[:n] = uniq
                self.b_uniq.copy_(self._pin_uniq, non_blocking=True)
                if n:
                    _u = np.asarray(uniq[:n], np.int64)
                    self._tot = int((crow[_u + 1] - crow[_u]).sum())
                else:
                    self._tot = 0
            return uniq
        self.b_qv[:nwin] = P['qv'][:nwin]
        if nwin < MAXWIN:
            self.b_qv[nwin:] = P['qv'][nwin - 1]
        self.b_qsv[:nwin] = P['qsv_w'][:nwin]
        if nwin < MAXWIN:
            self.b_qsv[nwin:] = P['qsv_w'][nwin - 1]
        _qb = P.get('qb8', P['qb_w'])
        if self.A8 and P.get('qb16') is not None:
            # ★A8：prep 已产出 fp16 位向量 ⇒ 一次拷贝（原路径要么 .cpu() 同步 44.6µs，
            #   要么 4~5 次位运算发射，实测两者等价，故都劣于此）
            self.b_qb16[:nwin].copy_(P['qb16'][:nwin])
            if nwin < MAXWIN:
                self.b_qb16[nwin:] = self.b_qb16[nwin - 1]
        elif self.A6:
            # ★A6：原路径是「CPU 打包 → 搬 GPU → .cpu() 搬回 → 解包 → 再搬 GPU」，每次查一次隐式同步。
            #   这里直接在 GPU 上按位展开（bitorder=big ⇒ 移位 7..0），**零同步**。
            _b = ((_qb[:nwin].unsqueeze(-1) >> self.bit_sh) & 1).to(torch.float16)
            self.b_qb16[:nwin].copy_(_b.reshape(nwin, 1024))
            if nwin < MAXWIN:
                self.b_qb16[nwin:] = self.b_qb16[nwin - 1]
        else:
            self.b_qb[:nwin] = _qb[:nwin]
            if nwin < MAXWIN:
                self.b_qb[nwin:] = _qb[nwin - 1]
            _u = np.unpackbits(self.b_qb.detach().cpu().numpy(), axis=1)   # [MAXWIN,1024]
            self.b_qb16.copy_(torch.from_numpy(_u).to(self.dev))
        qt = P.get('qtokv')
        if qt is not None:
            c = min(16, qt.shape[0])
            if self.A8 and qt.shape[0] >= 16:
                self.b_qtokv.copy_(qt[:16])       # ★A8：写满就不必先清零
            else:
                self.b_qtokv.zero_(); self.b_qtokv[:c] = qt[:c]
        # ★五表注入：P['extra_segs'] 由上层（token 位置表）给出，此处只写静态缓冲
        if self.A7 and not self._extra_dirty and (P.get('extra_segs') is None
                                                  or len(P.get('extra_segs')) == 0):
            pass                       # ★A7：上一查也没写过 ⇒ 无需再清（省一次 N 长 zero_）
        else:
            self.b_extra.zero_()
            self._extra_dirty = False
        _ex = P.get('extra_segs')
        if _ex is not None and len(_ex) > 0:
            _ei = torch.as_tensor(_ex, dtype=torch.long, device=self.dev)
            _ei = _ei[(_ei >= 0) & (_ei < self.N)]
            if _ei.numel() > 0:
                self.b_extra.index_fill_(0, _ei, True)
                self._extra_dirty = True
        A, uniq = self._fill_tids(P)
        if self.A7:
            self.b_A.copy_(torch.from_numpy(A), non_blocking=True)   # ★A7：一次 H2D，不再 .to() 中转
        else:
            self.b_A.copy_(torch.from_numpy(A).to(self.dev))
        if not self.A6: self.b_nwin.fill_(nwin)   # ★A6：b_nwin 无人读取，白发一次 kernel
        # 【已移除】旧 IDF 代理 λ：λ 现已在 _step 图内按"查询词在词法 top-1 段的覆盖率"精确算，
        #   b_lam 无人读取；保留这段会在 _load 里白做一次分词 + idf 查表。
        return uniq

    def _fill_tids_flat(self, P):
        """★A7：与逐 token 版语义逐位一致，但把 `add()` 闭包内联掉（每 token 少一次函数调用）。"""
        A = np.zeros((1 + MAXWIN, MAXUNIQ), np.float32)
        uniq = []; seen = {}; n = 0
        for t in P['tids_full']:
            if t is None: continue
            c = seen.get(t)
            if c is None:
                if n >= MAXUNIQ: continue
                c = n; seen[t] = c; uniq.append(t); n += 1
            A[0, c] = 1.0
        wn = P['tids_w']; nw = len(wn)
        for k in range(MAXWIN):
            for t in wn[k if k < nw else nw - 1]:
                if t is None: continue
                c = seen.get(t)
                if c is None:
                    if n >= MAXUNIQ: continue
                    c = n; seen[t] = c; uniq.append(t); n += 1
                A[1 + k, c] = 1.0
        return A, uniq

    def _fill_tids_np(self, P):
        """★A4：_fill_tids 的全 numpy 版（纯 Python 的逐 token 循环 → searchsorted 批量映射）。
        语义与逐 token 版逐位一致：uniq 按**首次出现顺序**取前 MAXUNIQ；窗口不足复制最后一个。"""
        # ★OOV 会产生 None（原实现用 `if t is None: return -1` 过滤），这里同样先滤掉
        full = np.array([t for t in P['tids_full'] if t is not None], dtype=np.int64)
        wn = [np.array([t for t in w if t is not None], dtype=np.int64)
              for w in (P.get('tids_w') or [])]
        parts = [full] + wn
        allv = np.concatenate(parts) if parts else np.empty(0, np.int64)
        if allv.size == 0:
            return np.zeros((1 + MAXWIN, MAXUNIQ), np.float32), []
        uq_all, first = np.unique(allv, return_index=True)
        uqo = uq_all[np.argsort(first, kind='stable')][:MAXUNIQ]      # 首次出现顺序，截断
        sv = np.sort(uqo); perm = np.argsort(uqo, kind='stable')
        # 排序值 → 原 slot 的映射（sv[p] == v ⇒ slot = perm[p]）
        A = np.zeros((1 + MAXWIN, MAXUNIQ), np.float32)
        if full.size:
            q = np.searchsorted(sv, full); ok = (q < sv.size)
            qq = np.where(ok, q, 0); ok = ok & (sv[qq] == full)
            A[0, perm[qq[ok]]] = 1.0
        for k in range(MAXWIN):
            w = wn[min(k, len(wn) - 1)] if wn else None
            if w is None or w.size == 0: continue
            q = np.searchsorted(sv, w); ok = (q < sv.size)
            qq = np.where(ok, q, 0); ok = ok & (sv[qq] == w)
            A[1 + k, perm[qq[ok]]] = 1.0
        return A, [int(x) for x in uqo]

    def _con_fill(self, uniq):
        """A1 开关（V10_A1）：开=预算权重后单次 index_copy_；关=原逐词算术。
        ★A1（物理极限速度）：词法权重已在灌入期预算（cdense = 完整 BM25 权重），
        每查每词只发 **1 次 index_copy_**。原实现每词要发 ~5 个图外算子
        （dl[cols] gather + 乘 + 除 + clamp + 乘 idf + index_add），32 词 ≈ 160 次发射。
        注：同一词在一段内只出现一次（cols 无重复），故 index_copy_ ≡ index_add_。"""
        self.b_CON.zero_()
        if self.A1D:
            crow = self.crow_np
            nt = len(uniq)
            if nt:
                u = np.asarray(uniq, dtype=np.int64)
                st = crow[u]; ln = crow[u + 1] - st
                cum = np.cumsum(ln); tot = int(cum[-1])
                if 0 < tot <= self.MAXFLAT:
                    if self._pin_i is None:
                        self._pin_i = torch.zeros(self.MAXFLAT, dtype=torch.int64).pin_memory()
                        self._pin_v = torch.zeros(self.MAXFLAT, dtype=torch.float32).pin_memory()
                        self._pin_i_np = self._pin_i.numpy()       # 零拷贝可写视图
                        self._pin_v_np = self._pin_v.numpy()
                        self._pre_ar = np.arange(self.MAXFLAT, dtype=np.int64)
                    if self.b_ci is None:
                        self.b_ci = torch.zeros(self.MAXFLAT, dtype=torch.long, device=self.dev)
                        self.b_cv = torch.zeros(self.MAXFLAT, dtype=torch.float32, device=self.dev)
                    self.b_CON[:nt].zero_()      # 只清用到的行；未用行被 A[:,i]=0 抹掉
                    d = st - (cum - ln)          # 每词的「全局 pos = d + 段内序号」
                    pos = np.repeat(d, ln) + self._pre_ar[:tot]
                    slot = np.repeat(np.arange(nt, dtype=np.int64), ln)
                    self._pin_i_np[:tot] = slot * self.N + self.ccol_np[pos]
                    self._pin_v_np[:tot] = self.cdense_np[pos]
                    self.b_ci[:tot].copy_(self._pin_i[:tot], non_blocking=True)
                    self.b_cv[:tot].copy_(self._pin_v[:tot], non_blocking=True)
                    self.b_CON.view(-1).index_copy_(0, self.b_ci[:tot], self.b_cv[:tot])
                    return
        if self.A1C:
            crow = self.crow_np
            nt = len(uniq)
            if nt:
                u = np.asarray(uniq, np.int64)
                st = crow[u]; ln = crow[u + 1] - st
                tot = int(ln.sum())
                if 0 < tot <= self.MAXFLAT:
                    if self.b_ci is None:
                        self.b_ci = torch.zeros(self.MAXFLAT, dtype=torch.long, device=self.dev)
                        self.b_cv = torch.zeros(self.MAXFLAT, dtype=torch.float32, device=self.dev)
                    # 常数次 numpy：不随词数增长
                    base = np.repeat(st, ln)                    # 每词 posting 起点
                    excl = np.repeat(np.cumsum(ln) - ln, ln)    # 每词的排他前缀
                    pos = base + np.arange(tot, dtype=np.int64) - excl
                    slot = np.repeat(np.arange(nt, dtype=np.int64), ln)
                    idx = slot * self.N + self.ccol_np[pos]
                    self.b_ci[:tot].copy_(torch.from_numpy(idx), non_blocking=True)
                    self.b_cv[:tot].copy_(torch.from_numpy(self.cdense_np[pos]), non_blocking=True)
                    self.b_CON.view(-1).index_copy_(0, self.b_ci[:tot], self.b_cv[:tot])
                    return
        if self.A1B:
            if self.b_ci is None:
                self.b_ci = torch.zeros(self.MAXFLAT, dtype=torch.long, device=self.dev)
                self.b_cv = torch.zeros(self.MAXFLAT, dtype=torch.float32, device=self.dev)
            # ★A1B：把 ≤32 段的 posting 拼成一条 flat 索引，**一次** index_copy_ 写完整个 CON。
            #   相比 A1 的 32 次发射再省 31 次；CPU 侧用 numpy 拼（无 GPU 同步）。
            crow, Nn = self.crow_np, self.N
            lens = [int(crow[t + 1] - crow[t]) for t in uniq]
            tot = sum(lens)
            if tot <= self.MAXFLAT and tot > 0:
                idx = np.empty(tot, np.int64); val = np.empty(tot, np.float32)
                o = 0
                for i, t in enumerate(uniq):
                    L = lens[i]
                    if L <= 0: continue
                    s0 = int(crow[t])
                    idx[o:o + L] = i * Nn + self.ccol_np[s0:s0 + L]
                    val[o:o + L] = self.cdense_np[s0:s0 + L]
                    o += L
                self.b_ci[:o].copy_(torch.from_numpy(idx))
                self.b_cv[:o].copy_(torch.from_numpy(val))
                self.b_CON.view(-1).index_copy_(0, self.b_ci[:o], self.b_cv[:o])
                return
        if self.A1:
            cd, co, crow = self.cdense, self.ccol, self.crow_np
            for i, t in enumerate(uniq):
                s0 = int(crow[t]); s1 = int(crow[t + 1])
                if s1 <= s0: continue
                self.b_CON[i].index_copy_(0, co[s0:s1], cd[s0:s1])
            return
        k1, b = 0.9, 0.4
        for i, t in enumerate(uniq):
            s0 = int(self.crow_np[t]); s1 = int(self.crow_np[t + 1])
            if s1 <= s0: continue
            cols = self.ccol[s0:s1]; tf = self.cval[s0:s1]
            norm = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * self.dl[cols] / self.avg)).clamp(min=1e-9)
            self.b_CON[i].index_add_(0, cols, norm * self.idf_t[t])

    @torch.no_grad()
    def _step(self):
        """统一入口：把「可写张量」作为参数传给 _step_body（CMP 时走编译版）"""
        _a = self.b_A16 if self.G3 else self.b_A
        _args = (self.b_CON, _a, self.b_qv, self.b_qsv, self.b_qtokv, self.b_out)
        if self.CMP:
            return self._stepc(*_args)
        return self._step_body(*_args)
    @torch.no_grad()
    def _step_body(self, CON, Araw, qv, qsv, qtokv, out):
        """全部用静态缓冲计算（可在 graph 内运行）"""
        N, dev = self.N, self.dev
        # ★CMP：可写/会被图外更新的张量一律走参数（Inductor 不跟踪全局张量的写入）
        A = Araw.float() if self.G3 else Araw
        LEX = A @ CON                                            # [1+MAXWIN, N]
        sc_full = LEX[0]
        _MGON = False
        # ★TOP1 的局部状态（绝不写 self.*：Inductor 不跟踪全局张量写入）
        _sem2_early = None
        _top3_early = None
        _ti_full = None
        W = LEX[1:]                                              # [MAXWIN,N]
        # ★对齐 query()：语义候选走 512 维投影（59 MB）而非全 2048 维（236 MB）
        # ★通道并行实测失败（两规模均 −0.18ms）：块结构零填充使 MAC 翻倍，
        #   而这两条 GEMM 是占用率/延迟受限（15 MFLOP 花 276µs ≈ 54 GFLOP/s），
        #   不是带宽受限 ⇒ 合并无益。改回两条独立 GEMM，但统一 fp16 使两路口径一致。
        if self.DCH in ('sig', 'sigsvd', 'sigblm'):
            # ★C1：稠密候选只算必要子空间（'sig'=512 维，读 59MB 而非 192MB）
            _q5 = ((qv @ self.P512_h).float() if self.A5
                   else (qv.float() @ self.P512))
            _q5 = _q5 / _q5.norm(dim=1, keepdim=True).clamp(min=1e-8)
            if self.DCH == 'sig' and self.MG and self.T5:
                # ★MG：先由 sc_full 取 top-10（不依赖 sims）⇒ 提前算 v512 ⇒ 9 行一次 GEMM
                top_lex = torch.topk(sc_full, TOP10).indices
                top3 = top_lex[:3]
                _v = qv[-1] + (self.SEG_f[top3].mean(0) if (self.FIVE is False and self.F2)
                               else self.SEG[top3].float().mean(0))
                _v = _v / _v.norm().clamp(min=1e-8)
                _v512 = ((_v.half() @ self.P512_h).float() if self.A5 else (_v @ self.P512))
                _v512 = _v512 / _v512.norm().clamp(min=1e-8)
                _Q9 = torch.cat([_q5.half(), _v512.half().unsqueeze(0)], 0)     # [MAXWIN+1, 512]
                _D9 = (_Q9 @ self.SEG512_T).float()                             # [MAXWIN+1, N]
                sims = _D9[:MAXWIN]
                sem2 = _D9[MAXWIN]
                ALL = torch.cat([sims, W], 0)                                   # 16 行（sc_full 行已由 top_lex 提供）
                _MGON = True
            elif self.DCH == 'sig':
                sims = (_q5.half() @ self.SEG512_T).float()
            else:
                _qs = qsv.float()
                _qs = _qs / _qs.norm(dim=1, keepdim=True).clamp(min=1e-8)
                _col = {'q5': _q5.half(), 'qb': self.b_qb16, 'qs': _qs.half()}
                sims = (torch.cat([_col[k] for k in self.QS], 1) @ self.M_D).float()
            if not _MGON:   # ★MG 已把 ALL 构造成 16 行（sc_full 行由 top_lex 单独提供），不能再拼回 17 行
                ALL = torch.cat([sims, W, sc_full.unsqueeze(0)], 0)      # 8+8+1 = 17 行
                # ★TOP1：原本 top3 是白嫖 `topk(ALL,·)` 的末行，导致 sem2 必须等第一次 topk 之后
                #   才能算 ⇒ 两次全库 topk 无法合并。这里用 3 次 argmax + 掩码**廉价独立**求出
                #   top3（≈7 个节点），于是 sem2 可以提前算好并作为第 18 行并入 ALL，
                #   一次 topk 同时产出 ti(前 17 行 top-10) / tlex(第 16 行) / tk2(第 17 行)。
                if (self.TOP1 and self.T5 and not self.T5S
                        and self.sem_mode == '512fp16' and N >= TOP10):
                    _mm = torch.zeros(N, dtype=torch.bool, device=dev)
                    _i1 = torch.argmax(sc_full)
                    _mm.index_fill_(0, _i1.reshape(1), True)
                    _i2 = torch.argmax(sc_full.masked_fill(_mm, float('-inf')))
                    _mm.index_fill_(0, _i2.reshape(1), True)
                    _i3 = torch.argmax(sc_full.masked_fill(_mm, float('-inf')))
                    _top3_early = torch.stack([_i1, _i2, _i3])
                    _v = qv[-1] + (self.SEG_f[_top3_early].mean(0)
                                   if (self.FIVE is False and self.F2)
                                   else self.SEG[_top3_early].float().mean(0))
                    _v = _v / _v.norm().clamp(min=1e-8)
                    _v512 = ((_v.half() @ self.P512_h).float() if self.A5
                             else (_v @ self.P512))
                    _v512 = _v512 / _v512.norm().clamp(min=1e-8)
                    _sem2_early = (_v512.half() @ self.SEG512_T).float()
                    ALL = torch.cat([ALL, _sem2_early.unsqueeze(0)], 0)      # 18 行
        elif self.ONEG:
            # ★★一次 GEMM 出三个 dense 通道：查询侧投影/归一化/拼接**必须全部在图内**，
            #   搬到 _load 会变成图外 eager 小算子（实测 score 0.86 → 1.19ms）。
            if self.A5:
                _q5 = (qv @ self.P512_h).float()
            else:
                _q5 = qv.float() @ self.P512
            _q5 = _q5 / _q5.norm(dim=1, keepdim=True).clamp(min=1e-8)
            _qs = qsv.float()
            _qs = _qs / _qs.norm(dim=1, keepdim=True).clamp(min=1e-8)
            _Q = torch.cat([_q5.half(), self.b_qb16, _qs.half()], 1)   # [MAXWIN,K_ONE]
            _D = (_Q @ self.M_ONE).float()                   # [MAXWIN,N]  ← 唯一一次发射
            sims = _D; blm = _D; svd = _D
            ALL = torch.cat([_D, W, sc_full.unsqueeze(0)], 0)      # 8+8+1 = 17 行
        else:
            # 512 投影必须在图内一次完成（搬到 _load 会变成一串 eager 小算子，实测 +0.19ms）
            _qv512 = ((qv @ self.P512_h).float() if self.A5
                      else (qv.float() @ self.P512))
            _qv512 = _qv512 / _qv512.norm(dim=1, keepdim=True).clamp(min=1e-8)
            sims = (_qv512.half() @ self.SEG512_T).float()
            _svd_all = (qsv.half() @ self.SVT_T16).float()
            blm = self.b_qb16 @ self.BLM16.t()              # [MAXWIN,N]
            svd = _svd_all
            ALL = torch.cat([sims, W, blm, svd, sc_full.unsqueeze(0)], 0)  # 33 行
        # ★小库安全（design note §90）：N < TOP10 时 topk 会 "selected index k out of range"。
        #   做法：尾部补 -inf 列凑够 TOP10 再 topk，随后把落到填充区的索引 clamp 回 [0, N-1]。
        #   重复索引对 index_fill_/池源拼接均无害（幂等/允许重复），且 N < TOP10 时池子本就是全库。
        if ALL.shape[1] < TOP10:
            _pad = torch.full((ALL.shape[0], TOP10 - ALL.shape[1]), float('-inf'),
                              dtype=ALL.dtype, device=dev)
            _, ti = torch.topk(torch.cat([ALL, _pad], 1), TOP10, dim=1)
            ti = ti.clamp(max=ALL.shape[1] - 1)
        elif _sem2_early is not None:
            # ★TOP1：一次 topk 取够 max(TOP10, KLEX, K2E)，行序：0..16 同原 ALL，17=sem2
            _K1 = max(TOP10, min(KLEX, N), min(K2E, N))
            _, _ti_full = torch.topk(ALL, _K1, dim=1)
            ti = _ti_full[:ALL.shape[0] - 1, :TOP10]     # 末行 sem2 不参与 cand
        else:
            _, ti = torch.topk(ALL, TOP10, dim=1)
        # ★算子去冗余（数值完全不变）：tlex = top-200(sc_full) 已按降序返回，
        #   故 top-10(sc_full) == tlex[:10]（扩散用），top-3(sc_m) == tlex[:3]（PRF 用）。
        #   依据：tlex ⊆ cand 且 tlex 覆盖全局前 200 ⇒ 在 cand 上取最大等价于全局最大。
        #   省掉 2 次 topk（57k 段上每次 topk 内部要发 ~4 个 kernel，是主导开销）。
        K_LEX = min(KLEX, N)
        if self.T5:
            # ★T5：把「词法 top-K」与「语义 top-K」合并成**一次** topk 调用。
            #   前提（T1 默认开）：top3 / sd 都来自 `ti` 末行（ALL 的末行就是 sc_full），不依赖 tlex，
            #   所以 sem2 可以提前算；随后把 [sc_full; sem2] 叠两行做一次 topk。
            #   等价性：tlex 仍是 sc_full 的 top-K（降序），tk2 仍是 sem2 的 top-K2；b_core 的取法不变。
            if not _MGON:
                top_lex = ti[-1]
            cand = torch.zeros(N, dtype=torch.bool, device=dev)
            cand.index_fill_(0, ti.reshape(-1), True)
            if _MGON:   # MG 下 ALL 少了 sc_full 行，须把它的 top-10 补进来（候选集与原实现一致）
                cand.index_fill_(0, top_lex, True)
            sd = None
            if self.NBt is not None:
                sd = top_lex[:10]
                cand.index_fill_(0, self.NBt[sd].reshape(-1), True)
            b_core = cand.clone()
            if not _MGON:
                top3 = _top3_early if _top3_early is not None else top_lex[:3]
                if _sem2_early is not None:
                    sem2 = _sem2_early          # ★TOP1：已在 GEMM 之后提前算好
                else:
                    v = qv[-1] + (self.SEG_f[top3].mean(0) if (self.FIVE is False and self.F2)
                                  else self.SEG[top3].float().mean(0))
                    v = v / v.norm().clamp(min=1e-8)
                    if self.sem_mode == '2048fp16':
                        sem2 = (v.half() @ self.SEGT_h).float()
                    elif self.sem_mode == '512fp16':
                        v512 = ((v.half() @ self.P512_h).float() if self.A5 else (v @ self.P512))
                        v512 = v512 / v512.norm().clamp(min=1e-8)
                        sem2 = (v512.half() @ self.SEG512_T).float()
                    else:
                        sem2 = self.SEG_f @ v
            if _ti_full is not None:
                # ★TOP1：不另发 topk，直接切那次合并 topk 的第 16/17 行（长度与原来严格一致，
                #   因为 _alloc_pidsrc 里 KPS 用的是 min(KLEX,N) 与 _k2len）
                tlex = _ti_full[ALL.shape[0] - 2, :K_LEX]
                _tk2 = _ti_full[ALL.shape[0] - 1]
                tk2 = _tk2 if self.T5S else _tk2[:min(K2E, N)]
            else:
                # ★T5S：tlex/tk2 在 T5 路径下**只当集合用**（顺序由 ti 末行提供）⇒ 不必排序，省一次 radixSort。
                _T = torch.topk(torch.stack([sc_full, sem2], 0), K_LEX, dim=1,
                                sorted=not self.T5S).indices
                tlex = _T[0]
            # ★T5S 修正：不排序时不能再切 `[:K2]`（那会变成 top-200 的任意 100 子集）。
            #   改为整行都收作语义候选（K2 个 → K_LEX 个），于是 tk2 仍是「sem2 的 top-K_LEX 集合」。
                tk2 = _T[1] if self.T5S else _T[1][:min(K2E, N)]
            if self.POPK:
                _src = ([ti.reshape(-1)] +
                        ([self.NBt[sd].reshape(-1)] if self.NBt is not None else []) +
                        [tlex, tk2])
                self.b_pidsrc.copy_(torch.cat(_src, 0))
            cand.logical_or_(self.b_extra)
            cand.index_fill_(0, tlex, True)
            pool = cand.clone()
            pool.index_fill_(0, tk2, True)
        else:
            K_LEX = min(KLEX, N)
            if self.T1:
                # ★T1：tlex 只需要**集合**（sd / top3 从 ti 末行免费取，因为 ALL 的末行就是 sc_full
                #   且 topk(ALL,·) 默认已按降序返回）⇒ sorted=False，省掉一次 radixSort
                tlex = torch.topk(sc_full, K_LEX, sorted=self.T1S is False).indices
                top_lex = ti[-1]
            else:
                _, tlex = torch.topk(sc_full, K_LEX)
                top_lex = tlex[:10]
            cand = torch.zeros(N, dtype=torch.bool, device=dev)
            cand.index_fill_(0, ti.reshape(-1), True)
            if self.NBt is not None:
                sd = top_lex[:10]
                cand.index_fill_(0, self.NBt[sd].reshape(-1), True)
            # ★核心池快照：位置与 query() 的 pool_core 完全一致（含扩散、不含五表/不含词法 top-200）
            #   z 统计量固定在此 ⇒ 五表只扩输出掩码 ⇒ 覆盖单调、增益按构造 ≥0
            b_core = cand.clone()
            cand.logical_or_(self.b_extra)          # 五表通道（同一通道内部的五张表）
            cand.index_fill_(0, tlex, True)
            pool1 = cand
            top3 = top_lex[:3] if self.T1 else tlex[:3]
            # ★F1b：SEG_f 本身就是 fp32，不必再 .float()（省 1 个 kernel，数值逐位相同）
            v = qv[-1] + (self.SEG_f[top3].mean(0) if self.FIVE is False and self.F2
                                 else self.SEG[top3].float().mean(0))
            v = v / v.norm().clamp(min=1e-8)
            if self.sem_mode == '2048fp16':
                sem2 = (v.half() @ self.SEGT_h).float()
            elif self.sem_mode == '512fp16':
                v512 = ((v.half() @ self.P512_h).float() if self.A5 else (v @ self.P512))
                v512 = v512 / v512.norm().clamp(min=1e-8)
                sem2 = (v512.half() @ self.SEG512_T).float()
            else:
                sem2 = self.SEG_f @ v
            if self.T4:
                # ★T4：sem2 唯一需要全库的理由是"取全库 top-100 作为候选"。若放弃 tk2，
                #   sem2 就只在候选集上需要（融合通道 Z[1] 被 pool 掩码，μ/σ 用 b_core ⊆ cand）
                _cl = [ti.reshape(-1)]
                if self.NBt is not None: _cl.append(self.NBt[sd].reshape(-1))
                _cl.append(tlex)
                pid1 = torch.cat(_cl, 0)
                _v512b = (v @ self.P512) if not self.A5 else (v.half() @ self.P512_h).float()
                _v512b = _v512b / _v512b.norm().clamp(min=1e-8)
                sem2 = torch.zeros(N, device=dev)
                sem2.index_copy_(0, pid1,
                                 (self.SEG512_T.index_select(1, pid1).t() @ _v512b.half()).float())
            if self.T1:
                tk2 = torch.topk(sem2, min(K2E, N), sorted=self.T1S is False).indices
            else:
                _, tk2 = torch.topk(sem2, min(K2E, N))
            pool = cand.clone()
            if not self.T4:
                pool.index_fill_(0, tk2, True)
        # ★标准化统计集固定在核心池（五表加入前的快照）：
        #   这样新增候选不会平移既有分数的 z 值，覆盖单调成立
        w = b_core.float(); cnt = w.sum().clamp(min=1.0)
        # ★对齐 query(svd_prf=True)：SVD 查询向量吸收 PRF top-3
        qsvf = qsv[-1] + torch.index_select(self.SVT, 0, top3).float().mean(0)
        _qsn = qsvf / qsvf.norm().clamp(min=1e-8)
        if self.T1:
            # ★T1：svd2 只在池位置需要（不参与候选生成；Z 又被 pool 掩码；μ/σ 用 b_core ⊆ cand ⊆ 来源）
            #   ⇒ 只 gather 这 ~570 行算点积（292KB），不再全库读 SVT_f（fp32 29.5MB@57.6k）
            _pl = [ti.reshape(-1)]
            if self.NBt is not None: _pl.append(self.NBt[sd].reshape(-1))
            _pl.append(tlex)
            if not self.T4: _pl.append(tk2)
            pid2 = torch.cat(_pl, 0)
            svd2 = torch.zeros(N, device=dev)
            svd2.index_copy_(0, pid2, self.SVT_f.index_select(0, pid2) @ _qsn)
        else:
            svd2 = self.SVT_f @ _qsn
        CH3 = torch.stack([sc_full, sem2, svd2], 0)
        mu = (CH3 * w).sum(1, keepdim=True) / cnt
        sd4 = ((((CH3 - mu) ** 2) * w).sum(1, keepdim=True) / cnt).clamp(min=1e-9).sqrt()
        if self.F2:
            # ★F2：折叠 —— 直接在 3 行上算 z 值，最后一次性 masked_fill（等价于原 where）
            _Zn = (CH3 - mu) / sd4
        else:
            Z = torch.where(pool.unsqueeze(0), (CH3 - mu) / sd4, torch.full_like(CH3, -1e18))
        # ★对齐 query()：conf = 查询词在【词法 top-1 段】里的覆盖率（图内可算，无需同步）
        #   ★捕获安全：不能用 CON[:, j1] 这种 0 维张量索引（会隐式同步），
        #     改为先算每段的查询词覆盖率向量，再用 gather 取 argmax 段的值。
        if self.LAMF:
            # ★LAMF：λ 固定 0.5 —— 实测该"覆盖率代理"是**负向**的（design note §50），且它还要 ~7 个 kernel。
            lam = 0.5
        else:
            _nq = A[0].sum().clamp(min=1.0)
            if self.A2:
                _j = torch.argmax(sc_full).view(1, 1).expand(self.b_CON.shape[0], 1)
                _row = torch.gather(self.b_CON, 1, _j).squeeze(1)
                _cov = ((_row > 0).float() * A[0]).sum() / _nq
            else:
                _covseg = ((self.b_CON > 0).float() * A[0].unsqueeze(1)).sum(0) / _nq
                j1 = torch.argmax(sc_full).view(1)
                _cov = torch.gather(_covseg, 0, j1).squeeze()
            lam = 0.5 * (1.0 - _cov)
        # ★★2026-11-16 svd 通道权重随词法置信度收缩（design note §326）★★
        #   原本是写死的 0.25（MaxSim 那项 0.3 也是写死的），与论文"融合权重是测得的
        #   词法置信度的函数、不是常数"直接矛盾。这里用**张量表达式**（不能 .item()，
        #   否则破坏 CUDA 图捕获）：w_svd = 0.25·(1−_cov)，_cov 就是 λ 用的同一个覆盖率。
        #   查询级权重 ⇒ 一轮四档仍共享同一条排序，不违反 P2。默认关。
        _w_svd = 0.25
        if os.environ.get('V10_SVD_ADAPT', '0') == '1':
            _w_svd = 0.25 * (1.0 - _cov)
        if self.F2:
            mix = (_Zn[0] + lam * _Zn[1] + _w_svd * _Zn[2]).masked_fill(~pool, -1e18)
        else:
            mix = Z[0] + lam * Z[1] + _w_svd * Z[2]
        # MaxSim：只在前 KPOOL 个池内候选（形状固定）；大库自动关闭时 Vt 为 None
        if getattr(self, 'Vt', None) is None:
            out.copy_(mix)
            if self.P3:
                if self.POPK:
                    _o = torch.topk(mix.index_select(0, self.b_pidsrc), self.PACKK).indices
                    self.b_ord.copy_(self.b_pidsrc.index_select(0, _o))
                else:
                    self.b_ord.copy_(_topk_clamp_n(mix, self.PACKK, N))
            return out
        if self.A3:
            # ★A3：池成员由 4 个**静态长度**的来源并成，不必对 [N] 做一次 ~20µs 的 topk。
            #   重复项对 index_copy_ 无害（同值覆盖）；不足 KPOOL 用 0 补齐
            #   （0 的极负分只会写进 ms[0]，而 ms 仅经 where(pool,…) 生效，且 0∈pool 时本就已在 pid 内）。
            _parts = [ti.reshape(-1)]
            if self.NBt is not None:
                _parts.append(self.NBt[sd].reshape(-1))
            _parts.append(tlex); _parts.append(tk2)
            _src = torch.cat(_parts, 0)
            pid = (_src[:KPOOL] if _src.numel() >= KPOOL else
                   torch.cat([_src, torch.zeros(KPOOL - _src.numel(), dtype=torch.long, device=dev)], 0))
        else:
            _kp = min(KPOOL, int(pool.numel()))             # ★小库：KPOOL 不能超过池长
            _pid = torch.topk(pool.float(), _kp).indices
            pid = (_pid if _kp == KPOOL else
                   torch.cat([_pid, torch.zeros(KPOOL - _kp, dtype=torch.long, device=dev)], 0))
        qq = qtokv.float(); Lq = qq.shape[0]
        dv = self.Vt[pid].reshape(KPOOL * 256, 64)
        dm = self.Mt[pid].reshape(KPOOL * 256)
        S = dv @ qq.t().half()
        S = S.masked_fill(~dm.unsqueeze(1), -1e4).reshape(KPOOL, 256, Lq).max(1).values
        ms = torch.zeros(N, device=dev); ms.index_copy_(0, pid, S.float().sum(1))
        mu2 = (ms * w).sum() / cnt
        sd5 = ((((ms - mu2) ** 2) * w).sum() / cnt).clamp(min=1e-9).sqrt()
        mix = mix + 0.3 * torch.where(pool, (ms - mu2) / sd5, torch.full_like(ms, -1e18))
        # ★五表候选的降级必须在 MaxSim 加分【之后】做，否则会被 MaxSim 抬回去
        if self.FIVE:
            _only5 = self.b_extra & (~b_core)
            _minc = torch.where(pool, mix, torch.full_like(mix, 1e18)).min()   # 基准须为池全体，非仅核心
            mix = torch.where(_only5, _minc - 1e-3, mix)
        out.copy_(mix)
        if self.P3:
            if self.POPK:   # ★POPK：mix 在池外恒为 -1e18 ⇒ 只需在池源空间里取 top-k（570 而非 N）
                _o = torch.topk(mix.index_select(0, self.b_pidsrc), self.PACKK).indices
                self.b_ord.copy_(self.b_pidsrc.index_select(0, _o))
            else:
                self.b_ord.copy_(_topk_clamp_n(mix, self.PACKK, N))
        return out

    @torch.no_grad()
    def _con_fill_g(self, uniq, CONf, ccol, cdense, crow_g, kk):
        """★CMP2：图内安全版 _con_fill（参数化版本，可交给 torch.compile 融合）。
        定长网格 TOTMAX，全部静态形状、无数值同步；无效网格位写到丢弃槽 MAXUNIQ*N 并置 0。"""
        MAXU = MAXUNIQ
        st = crow_g.index_select(0, uniq)
        ln = crow_g.index_select(0, uniq + 1) - st
        cum = torch.cumsum(ln, 0)
        tot = cum[-1]
        ok = kk < tot
        slot = torch.searchsorted(cum, kk, right=True).clamp(max=MAXU - 1)
        d = st - (cum - ln)
        pos = (d.index_select(0, slot) + kk).clamp(0, self.nnz - 1)
        flat = slot * self.N + ccol.index_select(0, pos)
        val = cdense.index_select(0, pos)
        CONf.zero_()
        CONf.index_copy_(0,
                         torch.where(ok, flat, torch.full_like(flat, MAXU * self.N)),
                         torch.where(ok, val, torch.zeros_like(val)))
        return CONf

    def _con_fill_g_go(self):
        """入口：按 env 选择是否走编译版"""
        _a = (self.b_uniq, self.b_CONf, self.ccol, self.cdense, self.crow_g, self.b_k)
        if self.CMP2:
            return self._cfgc(*_a)
        return self._con_fill_g(*_a)

    def _build_g2(self):
        """★G2：为图内 _con_fill 准备静态资源；★G3 时再准备 pinned 连续块。"""
        if not self.G2:
            return
        crow = np.asarray(self.crow_np, np.int64)
        self.nnz = int(crow[-1])
        crow_ex = np.concatenate([crow, crow[-1:]])                 # 允许索引 V+1
        self.crow_g = torch.from_numpy(crow_ex).to(self.dev)
        # ★TOTMAX 是**图内可处理的总 posting 预算**（不用「MAXUNIQ×语料最长 posting」这个松上界：
        #   那个界会把 nfc 推到 262144，而实际 tot 只有 176，网格本身就要 53µs）。
        #   超预算的查询由 _load 侧 Python 判定并回落到「图外 confill + 纯 step 图」，结果仍然正确。
        #   默认随库规模定标：clamp(next_pow2(2N), 8192, 65536)。
        _tm = min(65536, max(8192, 1 << (max(1, 2 * self.N) - 1).bit_length()))
        _tm_env = os.environ.get('V10_TOTMAX')          # 默认必须用 None；写成 '0' 会被 or 判为真值
        self.TOTMAX = int(_tm_env) if _tm_env else _tm
        self.b_k = torch.arange(self.TOTMAX, dtype=torch.long, device=self.dev)
        self.b_uniq = torch.full((MAXUNIQ,), self.V, dtype=torch.long, device=self.dev)
        self.b_CONf = torch.zeros(MAXUNIQ * self.N + 1, device=self.dev)
        self.b_CON = self.b_CONf[:MAXUNIQ * self.N].view(MAXUNIQ, self.N)
        if self.G3:
            # ★G3：fp16 连续块 → 图内一次 H2D，之后全用视图（零 kernel）。5 个独立分段：qv|qb16|qsv|qt|A
            self.OFF_QV = 0
            self.OFF_QB = MAXWIN * self.H
            self.OFF_QS = self.OFF_QB + MAXWIN * 1024
            self.OFF_QT = self.OFF_QS + MAXWIN * 128
            self.OFF_A = self.OFF_QT + 16 * 64
            self.TOT_IN = self.OFF_A + (1 + MAXWIN) * MAXUNIQ
            self.b_INP = torch.zeros(self.TOT_IN, dtype=torch.float16, device=self.dev)
            self.pin_INP = torch.zeros(self.TOT_IN, dtype=torch.float16).pin_memory()
            self.pin_INP_np = self.pin_INP.numpy()
            self.b_qv = self.b_INP[self.OFF_QV:self.OFF_QB].view(MAXWIN, self.H)
            self.b_qb16 = self.b_INP[self.OFF_QB:self.OFF_QS].view(MAXWIN, 1024)
            self.b_qsv = self.b_INP[self.OFF_QS:self.OFF_QT].view(MAXWIN, 128)
            self.b_qtokv = self.b_INP[self.OFF_QT:self.OFF_A].view(16, 64)
            self.b_A16 = self.b_INP[self.OFF_A:self.TOT_IN].view(1 + MAXWIN, MAXUNIQ)
            self.b_uniq = torch.full((MAXUNIQ,), self.V, dtype=torch.long, device=self.dev)
            print('   [V9MaxGraph] G3：load 走 pinned 连续块（%d fp16 ⇒ 每次 1 条 H2D）'
                  % self.TOT_IN, flush=True)
        self._pin_uniq = torch.full((MAXUNIQ,), self.V, dtype=torch.long).pin_memory()
        self._pin_uniq_np = self._pin_uniq.numpy()
        print('   [V9MaxGraph] G2：CON 图内生成，TOTMAX=%d（nnz=%d）'
              % (self.TOTMAX, self.nnz), flush=True)

    def _build_dch(self):
        """★惰性构建 DCH 所需的稠密候选矩阵（必须在 M_ONE/ONEG 决定之后）。"""
        if self.DCH == 'sigsvd':
            self.M_D = torch.cat([self.SEG512_T, self.SVT_T16], 0).contiguous()
            self.QS = ('q5', 'qs')
        elif self.DCH == 'sigblm':
            self.M_D = torch.cat([self.SEG512_T, self.BLM16.t()], 0).contiguous()
            self.QS = ('q5', 'qb')
        elif self.DCH == 'full' and self.M_ONE is not None:
            self.M_D = self.M_ONE; self.QS = ('q5', 'qb', 'qs')
        if self.DCH != 'full':
            print('   [V9MaxGraph] DCH=%s（稠密候选维数 %d）'
                  % (self.DCH, 512 if self.DCH == 'sig' else self.M_D.shape[0]), flush=True)

    def _capture(self, fn):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3): fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        ok = False
        for mode in ('relaxed', None):
            try:
                if mode:
                    with torch.cuda.graph(g, capture_error_mode=mode):
                        fn()
                else:
                    with torch.cuda.graph(g):
                        fn()
                ok = True
                print('   Graph 捕获成功（mode=%s）' % mode, flush=True)
                break
            except Exception as e:
                import traceback
                print('   捕获失败（mode=%s）：%s' % (mode, type(e).__name__), flush=True)
                print('   ---- 完整堆栈 ----', flush=True)
                print(traceback.format_exc()[-1200:], flush=True)
                if os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '').find('expandable_segments') >= 0:
                    print('   ★ 原因：PYTORCH_CUDA_ALLOC_CONF 含 expandable_segments=True，'
                          'PyTorch 不支持该分配器下的 CUDA Graph 捕获', flush=True)
                g = torch.cuda.CUDAGraph()
        if not ok:
            return None
        return g

    def _alloc_pidsrc(self):
        """★POPK：为「pack 顺序只在池空间里取」准备静态池源缓冲（长度可静态推导）。
        ALL 行数随 DCH 分支不同：sig/sigsvd/sigblm 与 ONEG 都是 17；三通道小库分支是 33。"""
        _mg_on = self.MG and self.T5 and self.DCH == 'sig'
        # ★MG 下 ALL 少了 sc_full 这一行（其 top-10 由 top_lex 单独提供）⇒ 行数少 1
        rows = (MAXWIN + MAXWIN) if _mg_on else (17 if (self.DCH != 'full' or self.ONEG) else 33)
        kk = 0 if self.NBt is None else int(self.NBt.shape[1])
        # 10 取自 ti 的末行（NBt 扩散只取 top-10），故 NBt 贡献 10*kk
        _k2len = min(KLEX if self.T5S else K2E, self.N)
        self.KPS = (rows * TOP10) + (10 * kk) + min(KLEX, self.N) + _k2len
        self.b_pidsrc = torch.zeros(self.KPS, dtype=torch.long, device=self.dev)
        print('   [V9MaxGraph] POPK：池源 %d 个（rows=%d, kk=%d）' % (self.KPS, rows, kk), flush=True)

    def build_graph(self, P0):
        """用一条真实查询做形状基准，捕获整张图（G2 时另捕获一张「纯 step」备用图）"""
        self._build_dch()
        self._build_g2()
        self._alloc_pidsrc()
        if self.CMP2 and not hasattr(self, '_cfgc'):
            self._cfgc = torch.compile(self._con_fill_g, dynamic=False)
            print('   [V9MaxGraph] CMP2：_con_fill_g 已交给 torch.compile', flush=True)
        if self.CMP and not hasattr(self, '_stepc'):
            try:
                import torch._inductor.config as _ic
                _ic.triton.cudagraphs = False      # 外层已有手工 CUDA 图，禁用 Inductor 自己的图
            except Exception:
                pass
            _mode = os.environ.get('V10_CMPMODE', 'max-autotune-no-cudagraphs')
            _full = os.environ.get('V10_CMPFULL', '0') == '1'
            self._stepc = torch.compile(self._step_body, dynamic=False,
                                        fullgraph=_full,
                                        **({} if _mode == 'default' else {'mode': _mode}))
            print('   [V9MaxGraph] CMP：_step_body 已交给 torch.compile', flush=True)
        uniq = self._load(P0)
        if not self.G2:
            self._con_fill(uniq)     # CON 依赖 uniq 的术语，图外（CPU 侧每查重做）
            self._graph = self._capture(self._step)
            self._graph1 = None
            return self._graph
        # ★G2 双图：g = 图内 CON(+G3 的 H2D) + step；g1 = 纯 step（tot 超 TOTMAX 时回落）
        if self.G3:
            self._graph = self._capture(lambda: (self.b_INP.copy_(self.pin_INP, non_blocking=True),
                                                 self.b_uniq.copy_(self._pin_uniq, non_blocking=True),
                                                 self._con_fill_g_go(), self._step()))
        else:
            self._graph = self._capture(lambda: (self._con_fill_g_go(), self._step()))
        self._graph1 = self._capture(self._step)
        return self._graph

    def _score_after_load(self, uniq):
        """_load 之后的全部打分。G2/G3 且 tot≤TOTMAX 时 confill 在图内（CPU 侧零发射）。"""
        if self.G3:
            if self._tot <= self.TOTMAX:
                self._graph.replay()
                return False            # 未走图外 confill
            # 回落：G3 的 _load 不发任何 GPU 算子，故这里必须先补 pinned→GPU 的 H2D
            self.b_INP.copy_(self.pin_INP, non_blocking=True)
            self.b_uniq.copy_(self._pin_uniq, non_blocking=True)
            self._con_fill(uniq); self._graph1.replay()
            return True
        if self.G2:
            if self._tot <= self.TOTMAX:
                self._graph.replay()
                return False            # 未走图外 confill
            self._con_fill(uniq); self._graph1.replay()
            return True
        self._con_fill(uniq); self._graph.replay()
        return True

    @torch.no_grad()
    def query_graph(self, P):
        uniq = self._load(P)
        self._score_after_load(uniq)
        return self.b_out
