#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lib65_reader_c.py —— 把 c-gpt / c-het 接成 reader（design note §217）。

两条臂与 Qwen 读者的**唯一差别**是模型本体；prompt 模板、包内容、判分全部同一口径，
否则读者轴就不成立。两条臂的已核实属性：

|            | c-gpt (`GPT700_V2/step_final.pt`)            | c-het (`HET700/step_46061.pt`)                     |
|:--|:--|:--|
| 模型类     | `gpt2_matrix.GPT2`（rope=True, h=3115）      | `tabby8_het_train.V492Model`（het5 专家池）        |
| 张量       | 148（wte / blocks.N.{ln1,attn.qkv,attn.proj,ln2,fc,fcp} / ln_f / lm_head） | 883（同上 backbone + 专家/记忆/routing/bridge） |
| 几何       | 768 × 12 层 × 12 头，RoPE（无 wpe）          | 768 × 12 层 × 12 头                                |
| 词表       | 50257（GPT-2）                               | 50257（GPT-2）                                     |
| seed       | 42                                           | 42                                                 |
| 训练数据   | fineweb_700_4096_c90d834d (md5 c90d834d…)    | 同一份                                             |

★动态扩增（`_DYN511`）是**数据层**实现的（`C4DataLoader` 把上一行末 512 个 token 拼到前面，
模型侧只用 `_LAB511` 把前 511 位设成 -100 不计损失）。所以 dyn0 / dyn1 在这里是**接口选择**：
  · dyn0 = prefix-free，包单独喂 —— 与 Qwen reader 公平对比必须用这档
  · dyn1 = 把该段左侧 511 个**真实** token 一并喂进去（我们的索引手里有完整段序列，供得出）
这样"索引 ↔ 窗口"的接缝才真正接上，也是这两条臂与本系统的结合点。
"""
import os
import sys
import time

import torch

SNAP = os.environ.get('SNAP_V7OPT', '<DATA_ROOT>')
TOK_PATH = os.environ.get('GPT2_TOK', '<DATA_ROOT>')
# ★GPT-2 没有 chat template，用与 Qwen 读者同构的纯文本模板（system 段并进正文）
PROMPT = ('You are a careful reading comprehension engine. Answer the question using ONLY '
          'the provided context. If the context does not contain the answer, output "unknown".\n'
          'Context:\n{ctx}\n\nQuestion: {q}\n\nAnswer concisely:')
CTX_WIN = 511   # c-het 动态扩增的左看窗口

HET_ENV = {  # 逐项取自 <DATA_ROOT> 的 [CALIBER-ENV] 行
    'TABBY_CHUNK': 256, 'TABBY_COMPILE': 0, 'TABBY_DYNEXP': 1, 'TABBY_EC_THRESH': 45.0,
    'TABBY_EXCONV_CKPT': 1, 'TABBY_FFN_H': 376, 'TABBY_FREECACHE': 0, 'TABBY_FUSECE': 0,
    'TABBY_GEN5': 1, 'TABBY_GEN5_BIAS': 1.5, 'TABBY_GEN5_FAST': 1, 'TABBY_GRADCKPT': 1,
    'TABBY_HET_CAP': 1.0, 'TABBY_HET_CONV': 1, 'TABBY_HET_CONV_HW': 500, 'TABBY_HET_CONV_K': 2,
    'TABBY_HET_MINCAP': 0, 'TABBY_HET_RET': 1, 'TABBY_HET_RET_HW': 64, 'TABBY_IPRREUSE': 1,
    'TABBY_LAST40': 0, 'TABBY_LIB': 0, 'TABBY_LOCALWIN': 512, 'TABBY_LOCK_K': 8,
    'TABBY_MEM_CLASS': 'memts', 'TABBY_MEM_LEVELS': 3, 'TABBY_MEM_NC': 16, 'TABBY_MEM_NOGRAD': 0,
    'TABBY_MEM_ON': 1, 'TABBY_MEM_OUTSIDE_CKPT': 1, 'TABBY_MEM_P': 8, 'TABBY_NOF6HOOK': 1,
    'TABBY_NOITEM': 0, 'TABBY_NU_W': '384,0,0,725,0', 'TABBY_READ': 'mem+win',
    'TABBY_RET_EPSMAX': 0.05, 'TABBY_ROUTEP': 0, 'TABBY_SCALE_MODE': 'n_free',
    'TABBY_STU_INPOOL': 1, 'TABBY_STU_WD': 1.0,
}



def _restore_env(ckpt_path):
    """按训练器 `_run_eval_only` 的同一口径复原 TABBY_* 环境（design note §217）。

    ★为什么必须这样做：架构由 TABBY_* 决定，漏掉任何一项（实测漏 `TABBY_TOPK=3` 与
      `TABBY_WIN_BACKEND=fused`）建出来的模型**键仍对得上、CE 却是 7.9 而不是 3.65** ——
      一个"字典能载入但模型不是那个模型"的静默错误。所以这里不手抄 env，
      而是与训练器一致：先解析 ckpt 同目录 train.log 的 CALIBER-ENV/CONFIG-ENV，再用 ckpt 自带 env 覆盖。
    """
    d = os.path.dirname(os.path.abspath(ckpt_path))
    log = os.path.join(d, 'train.log')
    if not os.path.exists(log):
        log = os.path.join(os.path.dirname(d), 'train.log')
    n = 0
    if os.path.exists(log):
        import re
        with open(log, 'r', errors='ignore') as f:
            for line in f:
                if 'CALIBER-ENV' in line or 'CONFIG-ENV' in line:
                    for m in re.finditer(r'(TABBY_[A-Za-z0-9_]+)=([^\s|]+)', line):
                        os.environ[m.group(1)] = m.group(2)
                        n += 1
    try:
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        envd = ck.get('tabby_env') or ck.get('env') or {}
        for k, v in envd.items():
            if str(k).startswith('TABBY'):
                os.environ[str(k)] = str(v)
                n += 1
    except Exception:
        pass
    return n

class ReaderC:
    """与 `lib65_qwen.Reader` 同接口（answer / ntok / max_new / max_in / calls）。"""
    _inst = {}

    def __init__(self, kind, path, dev='cuda', max_new=24, max_in=4096, dtype=torch.float32,
                 dyn='dyn0'):
        self.kind = kind
        self.path = path
        self.dev = dev
        self.max_new = int(max_new)
        self.max_in = int(max_in)
        self.dyn = dyn
        self.calls = 0
        self.gen_tok = 0
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(TOK_PATH)
        self.tok.padding_side = 'left'
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if SNAP not in sys.path:
            sys.path.insert(0, SNAP)
        self.model = self._build(dtype)
        self.model.eval()
        self.code_hash = self._code_hash()

    def _code_hash(self):
        # ★每条臂的模型代码要与它 checkpoint 的 caliber.json 记录一致（design note §217）；
        #   本文件只**记录**，不一致由调用方/门禁判定，不在这里静默兜底。
        import hashlib
        mod = 'gpt2_matrix.py' if self.kind == 'cgpt' else 'tabby8_het_train.py'
        p = os.path.join(SNAP, mod)
        if not os.path.exists(p):
            return {'module': mod, 'md5': None}
        return {'module': mod, 'path': p,
                'md5': hashlib.md5(open(p, 'rb').read()).hexdigest()[:12]}

    # ---- 两个模型的构造 + 权重载入（严格 load_state_dict，绝不容忍静默丢键）----
    def _build(self, dtype):
        sd = torch.load(self.path, map_location='cpu', weights_only=False)
        sd = sd.get('model_state', sd)
        if self.kind == 'cgpt':
            import gpt2_matrix as GM
            m = GM.GPT2(vocab=50257, dim=768, layers=12, heads=12, ctx=4096,
                        ffn_ratio=3115.0 / 768.0, rope=True)
        else:
            # ★c-het 的**生产构建路径**是 mx_build.wire + construct（design note §217）：
            #   `[LIBRARY-BASE]` 日志指向 cascade_memory_fast_base，但那只是库基座；
            #   真正把 TabbyBlock/memts 记忆/het5 专家池装进 V492Model 的是
            #   `mx_build.wire(arm, layers, pool, ring)` → `pm.make_tabby8(...)`。
            #   架构由 TABBY_* 环境变量决定，所以必须先按 HET700 的 CALIBER-ENV 逐项设好，
            #   否则建出来的 block 结构会与 checkpoint 对不上（实测缺 12 个 experts 键、多 855 个键）。
            n_env = _restore_env(self.path)
            print('   [chet] 从 train.log/ckpt 复原 TABBY_* env：%d 项' % n_env, flush=True)
            os.environ['TABBY_DYNEXP'] = '0'   # ★reader 推理用 prefix-free；dyn1 由我们在文本层拼 511 token
            import mx_build
            # ★wire() 的语义是**给训练器模块打补丁**：它把 tabby8_het_train.V492Model 换成
            #   pm.make_tabby8(V492Model, pool_kind=het5, layers=12, ...) 的包装类。
            #   因此必须走"wire 之后从训练器模块取 V492Model"这条路径，
            #   与训练器 tabby8_het_train.py:856 构建口径逐字一致；
            #   先用 mx_build.construct() 建出来的不是同一个类（实测 CE 7.9 vs 训练记录 3.57）。
            mx_build.wire(arm='A2', layers=12, pool='het5', ring=1)
            import tabby8_het_train as HT
            m = HT.V492Model(vocab_size=50257, dim=768, num_heads=12, num_experts=HT.N_EXPERTS,
                             kraus_rank=HT.KRAUS_RANK, ricci_eta=HT.ETA, lr_metric=0.01,
                             bridge_coeff=5.0, grad_saturation=True, entropy_lipschitz=True,
                             init_mode='v45_tf0')
        missing, unexpected = m.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise SystemExit('[%s] 权重对不上：缺 %d 个键 %s / 多 %d 个键 %s'
                             % (self.kind, len(missing), missing[:6], len(unexpected), unexpected[:6]))
        return m.to(self.dev).to(dtype)

    @classmethod
    def get(cls, kind, path, **kw):
        key = (kind, path, kw.get('dyn', 'dyn0'))
        if key not in cls._inst:
            cls._inst[key] = cls(kind, path, **kw)
        return cls._inst[key]

    # ---- 与 Qwen 读者同一模板 ----
    def _text(self, ctx, q):
        return PROMPT.format(ctx=ctx, q=q)

    def _encode(self, text):
        ids = self.tok(text, return_tensors='pt', truncation=True,
                       max_length=max(8, self.max_in - self.max_new))['input_ids'][0]
        return ids

    # ★★2026-11-18（design note §485）反复读守卫★★
    #   现象：c-het 闭卷 100% 的预测是 "Answer concisely:\nAnswer concisely:\n…"，
    #   c-het 装库 80.8% 在"生成问题"。根因是这两条自训臂走**手写贪心解码**，
    #   而贪心只以 EOS 作停止条件 —— 一旦模型进入复读循环（OOD prompt 下极易发生），
    #   它就一路复读直到 max_new 用尽。
    #   处置：在 argmax 之前施加 (a) repetition penalty（对已生成 token 降权）
    #        与 (b) no-repeat-ngram-3（禁掉会构成已出现 3-gram 的 token）。
    #   ★两条臂一律同改，不做只在 chet 上特殊处理 —— 否则对照就不公平了。
    _RP = float(os.environ.get('READERC_REP_PENALTY', '1.25'))
    _NNG = int(os.environ.get('READERC_NO_REPEAT_NGRAM', '3'))

    def _anti_loop(self, row, gen_ids):
        """在给定 logits 行上做反复读。返回新的行张量。"""
        if not gen_ids:
            return row
        r = row.clone()
        pen = float(self._RP); n = int(self._NNG)
        if pen and pen > 1.0:
            idx = torch.tensor(sorted(set(int(x) for x in gen_ids)), device=r.device)
            v = r[idx]
            r[idx] = torch.where(v > 0, v / pen, v * pen)
        if n and n >= 2 and len(gen_ids) >= n - 1:
            pre = tuple(int(x) for x in gen_ids[-(n - 1):])
            banned = set()
            g = [int(x) for x in gen_ids]
            for i in range(n - 1, len(g)):   # ★R8：上界必须是 len(g)，不能 +1（否则 g[i] 越界）
                if tuple(g[i - (n - 1):i]) == pre:
                    banned.add(g[i])
            if banned:
                r[torch.tensor(sorted(banned), device=r.device)] = -float('inf')
        return r

    @torch.no_grad()
    def _greedy(self, ids):
        """无法用 HF .generate()，自己写贪心解码（这两条臂是自定义 nn.Module）。"""
        cur = ids.unsqueeze(0).to(self.dev)
        eos = self.tok.eos_token_id
        out = []
        for _ in range(self.max_new):
            logits = self.model(cur)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            nxt = int(torch.argmax(self._anti_loop(logits[0, -1], out)).item())
            if nxt == eos:
                break
            out.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], device=cur.device)], dim=1)
        self.gen_tok += len(out)
        return out

    @torch.no_grad()
    def answer(self, pairs, bs=1, style='v1', prefixes=None):
        """pairs: [(ctx_text, question)] → (answers, info)。

        ★★ bs 必须＝1（design note §218）。曾经为了让 c-het 快一点实现过真批处理，实测加速 4.9×，
          但 **bs=1 与 bs=8 的答案只有 3/8 一致**：这两条自训臂的 forward(ids) **没有 attention_mask**，
          左填充的 pad 是真 token，会参与注意力并改变 RoPE 位置 ⇒ 填充不是免费的。
          提速不能改变答案，所以这里固定 bs=1，把 4.9× 的加速放弃掉。
          代价：c-het 约 1.5 s/题（受它的固定前向开销支配，与序列长度几乎无关）。
        """
        out = []
        n_in = 0
        t0 = time.perf_counter()
        eos = self.tok.eos_token_id
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else eos
        for i in range(0, len(pairs), max(1, bs)):
            grp = pairs[i:i + max(1, bs)]
            texts = []
            for k, (ctx, q) in enumerate(grp):
                if prefixes and self.dyn == 'dyn1':
                    j = i + k
                    ctx = ((prefixes[j] + ' ' + ctx) if prefixes[j] else ctx)
                texts.append(self._text(ctx, q))
            enc = [self._encode(t) for t in texts]
            n_in += int(sum(x.numel() for x in enc))
            Tmax = max(int(x.numel()) for x in enc)
            batch = torch.full((len(enc), Tmax), pad, dtype=torch.long)
            for r, x in enumerate(enc):                     # 左填充
                batch[r, Tmax - x.numel():] = x
            cur = batch.to(self.dev)
            live = torch.ones(len(enc), dtype=torch.bool, device=self.dev)
            gen = [[] for _ in enc]
            for _ in range(self.max_new):
                logits = self.model(cur)
                if isinstance(logits, (tuple, list)):
                    logits = logits[0]
                _last = logits[:, -1]
                for r in range(len(enc)):
                    if bool(live[r]):
                        _last[r] = self._anti_loop(_last[r], gen[r])
                nxt = torch.argmax(_last, dim=-1)
                for r in range(len(enc)):
                    if not bool(live[r]):
                        continue
                    t = int(nxt[r].item())
                    if t == eos:
                        live[r] = False
                    else:
                        gen[r].append(t)
                if not bool(live.any()):
                    break
                cur = torch.cat([cur, nxt.view(-1, 1)], dim=1)
                self.gen_tok += int(live.sum().item())
            for r in range(len(enc)):
                out.append(self.tok.decode(gen[r], skip_special_tokens=True).strip())
            self.calls += 1
        info = {'n_in_tok': n_in, 'n_out': len(out),
                'ms': round((time.perf_counter() - t0) * 1000.0, 1)}
        return out, info

    def ntok(self, s):
        return len(self.tok.encode(str(s)))
