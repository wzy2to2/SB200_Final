"""Render report.html from the CSVs written by build.py."""
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RANDOM = {'full': 3621 / 731910, 'holdout': 680 / 728597}

SHORT = {
    'Scalar a + G prior': ('标量 a + G prior', '每个 TF 一个 activity a_j（原 TF-only 设计）'),
    'Cell A (kd_zero) + G prior': ('Cell A kd_zero + G prior', '每个细胞×TF 自由 A ≥ 0，敲低 TF 处 A=0'),
    'Cell A (free) + G prior': ('Cell A free + G prior', '每个细胞×TF 自由 A ≥ 0，敲低处不约束'),
    'Sigma(perturbation W) + cell A (kd_zero) + G prior': ('Sigma + Cell A kd_zero + G prior', '7 个 σ 因子，W 按扰动共享；2,000 步筛选'),
    'Sigma(perturbation W) + cell A (free) + G prior': ('Sigma + Cell A free + G prior', '同上，敲低处不约束'),
    'Cell A = a + δ, Gaussian penalty ≤0.1 + G prior': ('Cell A = a+δ，弱 penalty + G prior', 'λ_a ∈ {0, 0.001, 0.01, 0.1}，40 组'),
    'Cell A = a + δ, strong penalty 0.3–100, no G prior': ('Cell A = a+δ，强 penalty（无 G prior）', 'λ_a ∈ {0.3, 1, 3, 10, 100}，未收敛'),
    'TF-only (ratio)': ('TF-only（原 headline）', '参考模型'),
    'TF-only (total)': ('TF-only', '参考模型'),
    'TF-only + global program rank 3 (total)': ('TF-only + 全局程序 rank 3', '参考模型；rank 曾按 AUPRC 选'),
    'Sigma + TF (ratio)': ('Sigma + TF（每细胞 W）', '参考模型'),
    'LASSO': ('LASSO', '参考模型'),
    'DESeq2': ('DESeq2', '参考模型；只给 9,230 个显著对打分'),
}
SCORE = {'|z|': 'Wald |z|', '|conditional z|': '条件 Wald |z|', '|aG|': '|aG|', '|G|': '|G|',
         '|coef|': '|系数|', '|log2FC|': '|log2FC|'}


def params(r):
    if r.get('reference'):
        return '—'
    out = []
    if pd.notna(r.get('activity_penalty')):
        out.append(f"λ<sub>a</sub>={r['activity_penalty']:g}")
    f = r.get('prior_fraction', 0) or 0
    out.append('无 prior' if f == 0 else f"m={r['margin']:g}, f={f:g}")
    return ', '.join(out)


def fmt(x, kind):
    if pd.isna(x):
        return '—'
    if kind == 'ap':
        return f'{x:.4f}'
    if kind == 'pct':
        return f'{100 * x:.1f}%'
    return f'{int(x)}'


def norm_label(n):
    return {'total': 'total', 'ratio': 'ratio', 'external': '—'}[n]


def wide(sel, refs, scope, include_ratio_families):
    """One row per model/scoring with top-1k and top-5k metrics."""
    d = pd.concat([sel, refs], ignore_index=True)
    d = d[d.scope == scope]
    keep = (d.normalization != 'ratio') | d.reference.astype(bool) | d.family.isin(include_ratio_families)
    d = d[keep]
    idx = ['family', 'normalization', 'scoring']
    rows = []
    for key, g in d.groupby(idx, sort=False):
        r1 = g[g.top_k == 1000].iloc[0]
        r5 = g[g.top_k == 5000].iloc[0]
        rows.append({**r1.to_dict(), **{f'{c}_1k': r1[c] for c in ('known_hits', 'precision', 'recall', 'sign_accuracy')},
                     **{f'{c}_5k': r5[c] for c in ('known_hits', 'precision', 'recall', 'sign_accuracy')}})
    return pd.DataFrame(rows).sort_values('AUPRC', ascending=False)


def table_html(w, scope, leak_note):
    head = ('<tr><th rowspan="2">模型</th><th rowspan="2">size factor</th><th rowspan="2">排序</th>'
            '<th rowspan="2">选中参数</th><th rowspan="2">AUPRC</th><th rowspan="2">×随机</th>'
            '<th colspan="4">Top 1,000</th><th colspan="4">Top 5,000</th></tr>'
            '<tr><th>命中</th><th>precision</th><th>recall</th><th>方向正确</th>'
            '<th>命中</th><th>precision</th><th>recall</th><th>方向正确</th></tr>')
    body = []
    best_new = w.loc[~w.reference.astype(bool), 'AUPRC'].max()
    for _, r in w.iterrows():
        ref = bool(r['reference'])
        name, desc = SHORT.get(r['family'], (r['family'], ''))
        cls = 'ref' if ref else ''
        if not ref and r['AUPRC'] == best_new:
            cls = 'best'
        leak = ' <span class="tag leak">含先验边</span>' if (leak_note and not ref and (r.get('prior_fraction') or 0) > 0) else ''
        tag = ' <span class="tag">参考</span>' if ref else ''
        ratio = r['AUPRC'] / RANDOM[scope]
        body.append(
            f'<tr class="{cls}"><td><div class="m">{escape(name)}{tag}{leak}</div><div class="d">{escape(desc)}</div></td>'
            f'<td>{norm_label(r["normalization"])}</td><td>{SCORE.get(r["scoring"], r["scoring"])}</td><td class="p">{params(r)}</td>'
            f'<td class="num strong">{fmt(r["AUPRC"], "ap")}</td><td class="num">{ratio:.1f}×</td>'
            + ''.join(f'<td class="num">{fmt(r[c + "_1k"], k)}</td>' for c, k in
                      [('known_hits', 'int'), ('precision', 'pct'), ('recall', 'pct'), ('sign_accuracy', 'pct')])
            + ''.join(f'<td class="num">{fmt(r[c + "_5k"], k)}</td>' for c, k in
                      [('known_hits', 'int'), ('precision', 'pct'), ('recall', 'pct'), ('sign_accuracy', 'pct')])
            + '</tr>')
    rnd = RANDOM[scope]
    body.append(f'<tr class="rand"><td><div class="m">随机排序</div></td><td>—</td><td>—</td><td>—</td>'
                f'<td class="num">{rnd:.4f}</td><td class="num">1.0×</td>'
                + f'<td class="num">{1000 * rnd:.0f}</td><td class="num">{100 * rnd:.1f}%</td><td class="num">—</td><td class="num">—</td>'
                + f'<td class="num">{5000 * rnd:.0f}</td><td class="num">{100 * rnd:.1f}%</td><td class="num">—</td><td class="num">—</td></tr>')
    return f'<div class="scroll"><table>{head}{"".join(body)}</table></div>'


def score_pivot(sel, refs):
    d = pd.concat([sel, refs], ignore_index=True)
    d = d[(d.normalization != 'ratio') | d.reference.astype(bool)]
    d = d[((d.scope == 'holdout') & (d.top_k == 1000)) | ((d.scope == 'full') & (d.top_k == 5000))]
    order = ['|G|', '|aG|', '|z|', '|conditional z|']
    rows = []
    for fam, g in d.groupby('family', sort=False):
        if g.reference.astype(bool).any() and fam in ('LASSO', 'DESeq2', 'Sigma + TF (ratio)'):
            continue
        name = SHORT.get(fam, (fam,))[0]
        cells = []
        for s in order:
            x = g[g.scoring == s]
            if x.empty:
                cells.append('<td class="num na">—</td>' * 2)
            else:
                h = x[x.scope == 'holdout'].AUPRC.iloc[0]
                f = x[x.scope == 'full'].AUPRC.iloc[0]
                cells.append(f'<td class="num">{h:.4f}</td><td class="num muted">{f:.4f}</td>')
        rows.append(f'<tr><td class="m">{escape(name)}</td>{"".join(cells)}</tr>')
    head = ('<tr><th rowspan="2">设计</th>' + ''.join(f'<th colspan="2">{SCORE[s]}</th>' for s in order) + '</tr>'
            '<tr>' + '<th>holdout</th><th>全部</th>' * len(order) + '</tr>')
    return f'<div class="scroll"><table class="compact">{head}{"".join(rows)}</table></div>'


def prior_effect(allm):
    d = allm[~allm.reference.astype(bool)]
    key = ['family', 'normalization', 'scoring', 'checkpoint']
    v = d[d.scope == 'validation'][key + ['margin', 'prior_fraction', 'activity_penalty', 'AUPRC']].rename(columns={'AUPRC': 'val'})
    f = d[(d.scope == 'full') & (d.top_k == 5000)][key + ['AUPRC']].rename(columns={'AUPRC': 'full'})
    h = d[(d.scope == 'holdout') & (d.top_k == 1000)][key + ['AUPRC', 'known_hits']].rename(columns={'AUPRC': 'hold', 'known_hits': 'hits'})
    m = v.merge(f, on=key).merge(h, on=key)
    rows = []
    for fam, sc, norm, ap in [('Scalar a + G prior', '|z|', 'total', None), ('Scalar a + G prior', '|z|', 'ratio', None),
                              ('Cell A (kd_zero) + G prior', '|G|', 'total', None), ('Cell A (free) + G prior', '|G|', 'total', None),
                              ('Cell A = a + δ, Gaussian penalty ≤0.1 + G prior', '|G|', 'total', 0.1)]:
        x = m[(m.family == fam) & (m.scoring == sc) & (m.normalization == norm)]
        if ap is not None:
            x = x[x.activity_penalty == ap]
        nop = x[x.prior_fraction == 0].iloc[0]
        sel = x.loc[x.val.idxmax()]
        top = x.loc[x.full.idxmax()]
        name = SHORT[fam][0] + f'（{norm}，{SCORE[sc]}' + (f'，λ<sub>a</sub>={ap:g}' if ap else '') + '）'
        for label, r in [('无 G prior', nop), ('验证集选出', sel), ('全网络 AUPRC 最高', top)]:
            p = '无 prior' if r.prior_fraction == 0 else f'm={r.margin:g}, f={r.prior_fraction:g}'
            rows.append(f'<tr><td class="m">{name if label == "无 G prior" else ""}</td><td>{label}</td><td class="p">{p}</td>'
                        f'<td class="num">{r.val:.4f}</td><td class="num">{r.full:.4f}</td><td class="num strong">{r.hold:.4f}</td>'
                        f'<td class="num">{int(r.hits)}</td></tr>')
    head = ('<tr><th>设计</th><th>设置</th><th>参数</th><th>验证 AUPRC</th><th>全部 AUPRC</th>'
            '<th>holdout AUPRC</th><th>holdout top-1k 命中</th></tr>')
    return f'<div class="scroll"><table class="compact">{head}{"".join(rows)}</table></div>'


def norm_table(sel):
    d = sel[(sel.scope == 'holdout') & (sel.top_k == 1000)]
    rows = []
    for (fam, sc), g in d.groupby(['family', 'scoring'], sort=False):
        if set(g.normalization) != {'ratio', 'total'}:
            continue
        t, r = g[g.normalization == 'total'].iloc[0], g[g.normalization == 'ratio'].iloc[0]
        better = 'ratio' if r.val_AUPRC > t.val_AUPRC else 'total'
        rows.append(f'<tr><td class="m">{escape(SHORT[fam][0])}</td><td>{SCORE[sc]}</td>'
                    f'<td class="num">{t.val_AUPRC:.4f}</td><td class="num">{r.val_AUPRC:.4f}</td>'
                    f'<td class="num">{t.AUPRC:.4f}</td><td class="num">{r.AUPRC:.4f}</td><td>{better}</td></tr>')
    head = ('<tr><th>设计</th><th>排序</th><th>验证 total</th><th>验证 ratio</th><th>holdout total</th>'
            '<th>holdout ratio</th><th>验证集更好</th></tr>')
    return f'<div class="scroll"><table class="compact">{head}{"".join(rows)}</table></div>'


CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a65;--line:#e4e1d8;--card:#fff;--ref:#f3f1ea;--best:#e8f3ec;--bestfg:#1e6b3a;--leak:#a4442a;--accent:#2c5d8f}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#17171a;--fg:#e9e7e1;--muted:#9a978f;--line:#33333a;--card:#1f1f23;--ref:#26262b;--best:#1d3326;--bestfg:#8fd3a6;--leak:#e58a6e;--accent:#8ab4e0}}
:root[data-theme="dark"]{--bg:#17171a;--fg:#e9e7e1;--muted:#9a978f;--line:#33333a;--card:#1f1f23;--ref:#26262b;--best:#1d3326;--bestfg:#8fd3a6;--leak:#e58a6e;--accent:#8ab4e0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 -apple-system,"Segoe UI","PingFang SC","Noto Sans CJK SC",sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 16px 64px}h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 8px;padding-top:8px;border-top:1px solid var(--line)}
.sub{color:var(--muted);margin:0 0 20px}p,li{max-width:900px}ul{padding-left:20px}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:8px;background:var(--card);margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:12.5px}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top;white-space:nowrap}
th{background:var(--ref);font-weight:600;font-size:12px;color:var(--muted)}td.num{text-align:right;font-variant-numeric:tabular-nums}
td.strong{font-weight:650}.m{font-weight:600}.d{color:var(--muted);font-size:11.5px;white-space:normal;max-width:300px}.p{color:var(--muted);font-size:12px}
tr.ref td{background:var(--ref)}tr.best td{background:var(--best)}tr.best .m{color:var(--bestfg)}tr.rand td{color:var(--muted);font-style:italic}
.tag{display:inline-block;font-size:10.5px;font-weight:500;padding:0 5px;border:1px solid var(--line);border-radius:4px;color:var(--muted);margin-left:4px}
.tag.leak{color:var(--leak);border-color:var(--leak)}.muted{color:var(--muted)}.na{color:var(--muted)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;margin:14px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px}.card b{display:block;font-size:20px;font-variant-numeric:tabular-nums}.card span{color:var(--muted);font-size:12px}
code{font-size:12px;background:var(--ref);padding:1px 4px;border-radius:3px}
"""


def main():
    sel = pd.read_csv(HERE / 'selected_metrics.csv')
    refs = pd.read_csv(HERE / 'reference_metrics.csv')
    allm = pd.read_csv(HERE / 'all_metrics.csv')
    for d in (sel, refs, allm):
        d['reference'] = d['reference'].astype(str).str.lower().eq('true')
    ratio_fams = ['Scalar a + G prior']
    hold = wide(sel, refs, 'holdout', ratio_fams)
    full = wide(sel, refs, 'full', ratio_fams)
    g = lambda fam, sc, sc_scope, k, norm='total', col='AUPRC': sel[(sel.family == fam) & (sel.scoring == sc) & (sel.normalization == norm) & (sel.scope == sc_scope) & (sel.top_k == k)][col].iloc[0]
    r = lambda fam, sc, sc_scope, k, col='AUPRC': refs[(refs.family == fam) & (refs.scoring == sc) & (refs.scope == sc_scope) & (refs.top_k == k)][col].iloc[0]
    glob_h = r('TF-only + global program rank 3 (total)', '|z|', 'holdout', 1000)
    tf_h = r('TF-only (total)', '|z|', 'holdout', 1000)
    de_h = r('DESeq2', '|log2FC|', 'holdout', 1000)
    sp_h = g('Cell A = a + δ, strong penalty 0.3–100, no G prior', '|conditional z|', 'holdout', 1000)
    cellA_h = max(g(f, '|G|', 'holdout', 1000) for f in ['Cell A (kd_zero) + G prior', 'Cell A (free) + G prior'])
    html = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GRN 进展对比</title><style>{CSS}</style></head><body><main>
<h1>G prior 与不同 A 设计：进展对比</h1>
<p class="sub">SB200 CRISPRi TF-knockdown GRN · 2026-11-30 · 10,209 细胞，3,936 基因，186 TF · 由 <code>experiments/progress_report_20261130/build.py</code> 与 <code>render.py</code> 生成</p>

<div class="cards">
<div class="card"><span>当前最好（holdout AUPRC）</span><b>{glob_h:.4f}</b><span>TF-only + 全局程序，Wald |z|（参考模型）</span></div>
<div class="card"><span>TF-only Wald |z| / DESeq2</span><b>{tf_h:.4f} / {de_h:.4f}</b><span>holdout AUPRC</span></div>
<div class="card"><span>新设计中最好</span><b>{sp_h:.4f}</b><span>Cell A = a+δ 强 penalty（λ<sub>a</sub>=100，≈ 标量），条件 Wald</span></div>
<div class="card"><span>Cell A + G prior（各 A 设计）</span><b>≤ {cellA_h:.4f}</b><span>随机 = {RANDOM['holdout']:.4f}</span></div>
</div>

<h2>结论</h2>
<ul>
<li><b>G prior 没有提高任何设计在留出边上的表现。</b>标量模型：total 下验证集选“无 prior”，ratio 下选 m=0、f=0.01（holdout 0.0155 vs 无 prior 0.0151，差别在噪声内）。最强 prior（m=0.05, f=0.01）把全部 groundtruth 上的 AUPRC 从 0.057 抬到 0.119（ratio 下到 0.140），但 holdout 从 0.0140 降到 0.0109：增益全部来自先验本身用到的边。Cell A 设计的验证集选了最强 prior，但 holdout 仍在随机水平（0.0012）。全部 groundtruth 上带 prior 的数字不能作为结果。</li>
<li><b>每个细胞自由的 A（kd_zero、free、sigma + A、弱 penalty 的 a+δ）在 holdout 上都等于随机</b>（AUPRC 0.0010–0.0017，随机 0.0009）。原因是 A·G 被用来拟合细胞间噪声：G 和标量模型的敲低响应几乎无关（相关中位数 0.07）。|G|、|aG|、条件 Wald 三种排序都救不回来。</li>
<li><b>唯一接近标量模型的 A 设计是强 penalty 的 a+δ</b>，而它好起来正是因为 penalty 把 A 压回了“每个 TF 一个常数”。λ<sub>a</sub> 越大越好；剩余差距（{sp_h:.4f} vs {tf_h:.4f}）主要来自训练没收敛（10,000 步只降了 2 次学习率，NLL 1.362 vs 1.356）。</li>
<li><b>排序方式比模型设计更关键。</b>同一个标量模型，Wald |z| 的 AUPRC 约是 |aG| 的 6 倍（holdout 0.0140 vs 0.0022）；强 penalty 的 a+δ 上条件 Wald 也是 |G| 的 2 倍多。目前所有有效信号都来自“标量 activity + Wald”这条线；全局程序校正在 holdout 上仍然最好（{glob_h:.4f}，比 TF-only 高 36%）。</li>
<li><b>size factor：</b>标量模型用 ratio 略好（holdout 0.0155 vs 0.0140，验证集 0.0200 vs 0.0172），所以下表中标量模型同时列出 ratio。Cell A 设计两种 size factor 都在随机水平，只列 total。</li>
</ul>

<h2>评价设置</h2>
<ul>
<li><b>holdout groundtruth：</b>seed 42 划分的 680 条测试边，对比 728,597 个未标注对（排除其他已知边、自环和 dcas9/tetr）。随机 AUPRC = {RANDOM['holdout']:.5f}。该划分在之前的实验中看过，结果属探索性。</li>
<li><b>全部 groundtruth：</b>RegulonDB 全部 3,621 条边，731,910 个候选对，随机 AUPRC = {RANDOM['full']:.5f}。带 G prior 的模型在这里会看到自己的 2,025 条先验边，标为 <span class="tag leak">含先验边</span>。</li>
<li><b>参数选择：</b>每个（设计，size factor，排序方式）用 682 条验证边上的 AUPRC 选一组超参数，然后报告这一组在两套 groundtruth 上的表现。使用全部已知边做先验的 fit 不参与。</li>
<li><b>排序：</b>标量模型的 |aG| = |a<sub>j</sub>G<sub>jg</sub>|；Cell A 模型的 |aG| 中 a<sub>j</sub> 取对照细胞里 A 的均值。条件 Wald 把拟合出的 A（和 W）当作固定值，只适合排序，不是校准过的 p 值。</li>
<li><b>方向正确</b>：top-k 中命中的已知边里，预测的激活/抑制与 RegulonDB 一致的比例；dual 边算正确。</li>
</ul>

<h2>表 1 · holdout groundtruth（680 条测试边）</h2>
<p>按 AUPRC 排序。绿色为新设计中最好的一行，灰色为参考模型。</p>
{table_html(hold, 'holdout', False)}

<h2>表 2 · 全部 groundtruth（3,621 条边）</h2>
<p>带 G prior 的模型在这里包含自己的先验边，数字偏高，只用于和以往报告对照。</p>
{table_html(full, 'full', True)}

<h2>表 3 · 排序方式对比（total size factor）</h2>
<p>每格左边是 holdout AUPRC，右边灰色是全部 groundtruth 的 AUPRC；每种排序方式各自在验证集上选参数。</p>
{score_pivot(sel, refs)}

<h2>表 4 · G prior 的作用</h2>
<p>同一设计内，不加 prior、验证集选出的设置、以及全部 groundtruth 上 AUPRC 最高的设置。m 是 margin，f 是先验初始权重占 NLL 的比例。</p>
{prior_effect(allm)}

<h2>表 5 · ratio 与 total size factor</h2>
<p>各自验证集选出的设置。</p>
{norm_table(sel)}

<h2>下一步</h2>
<ul>
<li>停止在 holdout 外评估 G prior；方向先验在这套数据上没有可迁移的信息。</li>
<li>如果继续 cell-level A：warm start 自标量模型并训练到收敛，用 λ<sub>a</sub> ∈ {{0.3, 1, 100}} 公平比较；或改成每个细胞一个敲低强度 κ<sub>i</sub>，或条件水平的稀疏 TF→TF 级联 A′。</li>
<li>主线仍是标量 + Wald：留一法全局程序验证 {glob_h:.4f}、每个 TF 的稀疏先验（broad responder 校正）、以及不依赖 RegulonDB 的模型选择准则。</li>
</ul>

<h2>文件</h2>
<ul>
<li><code>all_metrics.csv</code>：全部 {allm.checkpoint.nunique()} 个 checkpoint × 排序 × scope × top-k 的指标（含验证集）。</li>
<li><code>selected_metrics.csv</code>：验证集选出的设置；<code>reference_metrics.csv</code>：参考模型。</li>
</ul>
</main></body></html>"""
    (HERE / 'report.html').write_text(html, encoding='utf-8')
    print('wrote', HERE / 'report.html')


if __name__ == '__main__':
    main()
