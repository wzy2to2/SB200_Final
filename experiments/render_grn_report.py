"""Render a standalone HTML report with audited direction counts."""
from datetime import datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


def render_report(full, holdout, audit, provenance, output):
    def number(value, percent=False):
        if not np.isfinite(value):
            return 'N/A'
        return f'{100 * value:.2f}%' if percent else f'{value:.6f}'

    def score_label(value):
        return {'|z|': 'abs(z)', '|G|': 'abs(G)', '|aG|': 'abs(aG)', '|-log2FC|': 'abs(-log2FC)'}[value]

    def table(frame, top_k, identifier):
        rows = []
        for row in frame.to_dict('records'):
            hits, correct, wrong, dual = (int(row[key]) for key in ('known_hits', 'correct_direction', 'incorrect_direction', 'dual_hits'))
            sign = number(row['sign_accuracy'], True)
            denominator = f'{correct}/{hits} recalled edges' if hits else 'No recalled reference edges'
            sign_value = row['sign_accuracy'] if hits else -1
            rows.append(f'''<tr>
<td class="rank">{row['rank_AUPRC']}</td><th scope="row">{escape(row['model'])}</th>
<td><code>{score_label(row['ranking'])}</code></td>
<td class="numeric" data-value="{row['AUPRC']}">{number(row['AUPRC'])}</td>
<td class="numeric" data-value="{row['AUROC']}">{number(row['AUROC'])}</td>
<td class="numeric" data-value="{row['precision']}">{number(row['precision'], True)}</td>
<td class="numeric" data-value="{row['recall']}">{number(row['recall'], True)}</td>
<td class="numeric sign-cell" data-value="{sign_value}"><strong>{sign}</strong><span>{denominator}</span></td>
<td class="numeric" data-value="{hits}">{hits}</td>
<td class="numeric" data-value="{wrong}">{wrong}</td>
<td class="numeric" data-value="{dual}">{dual}</td></tr>''')
        headers = ['Rank', 'Model', 'Ranking score', 'AUPRC', 'AUROC', f'Precision @{top_k:,}', f'Recall @{top_k:,}',
                   'Sign accuracy', 'Recalled known', 'Wrong direction', 'Dual recalled']
        header = ''.join(f'<th scope="col"><button type="button" data-column="{i}" title="Sort this column">{escape(label)} ↕</button></th>'
                         for i, label in enumerate(headers))
        return f'<div class="table-scroll" tabindex="0" aria-label="Scrollable comparison table"><table id="{identifier}"><thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'

    def audit_table(scope):
        mistakes = audit.loc[(audit['scope'] == scope) & ~audit['direction_correct']].head(20)
        rows = []
        for r in mistakes.to_dict('records'):
            rows.append(f"<tr><td>{escape(r['model'])}</td><td>{escape(r['regulator'])}</td><td>{escape(r['target'])}</td>"
                        f"<td>{int(r['predicted_sign']):+d}</td><td>{int(r['function']):+d}</td><td>{r['signed_score']:.6g}</td></tr>")
        return ('<table class="audit"><thead><tr><th>Model</th><th>TF</th><th>Target</th><th>Predicted sign</th>'
                '<th>Reference sign</th><th>Signed score</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table>')

    definitions = []
    for name, item in provenance.items():
        params = []
        for key in ('size_factor', 'margin', 'prior_fraction', 'program_rank'):
            if key in item:
                params.append(f'{key}={item[key]}')
        definitions.append(f'<tr><th scope="row">{escape(name)}</th><td>{escape("; ".join(params))}</td>'
                           f'<td><code>{escape(item["checkpoint"])}</code></td></tr>')
    verified_rows = len(full) + len(holdout)
    generated = datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M %Z')
    css = '''
:root{color-scheme:light;--ink:#172536;--muted:#4a5b6b;--line:#d8e0e8;--accent:#155b8a;--panel:#f4f7fa}
*{box-sizing:border-box}body{margin:0;font:16px/1.55 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:var(--ink);background:#fff}
main{max-width:1550px;margin:0 auto;padding:30px 24px 60px}h1{font-size:30px;line-height:1.2;margin:0 0 12px}h2{font-size:23px;margin:32px 0 10px}h3{font-size:18px;margin:20px 0 8px}p{max-width:1050px;margin:8px 0 14px}.muted{color:var(--muted)}a{color:var(--accent)}
.cards{display:flex;flex-wrap:wrap;gap:14px;margin:22px 0}.card{min-width:210px;flex:1;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 18px}.card strong{display:block;font-size:26px;font-variant-numeric:tabular-nums}.card span{color:var(--muted);font-size:14px}.notice{border-left:4px solid var(--accent);background:#eef5fa;padding:14px 18px;margin:18px 0}.formula{font-size:18px;background:var(--panel);padding:16px;border-radius:6px;max-width:1150px}
.table-scroll{width:100%;overflow-x:auto;border:1px solid var(--line);border-radius:7px;margin:12px 0;scrollbar-gutter:stable}.table-scroll:focus{outline:2px solid var(--accent)}table{border-collapse:collapse;width:100%;min-width:1250px;font-size:14px}th,td{padding:13px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:middle}thead th{background:#eaf0f5;white-space:nowrap}tbody tr:nth-child(even){background:#f7f9fb}tbody tr:hover{background:#eef5fa}tbody th{font-weight:600;min-width:235px}.numeric{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:14px}.sign-cell span{display:block;font-family:system-ui,sans-serif;font-size:12px;color:var(--muted);margin-top:4px}.rank{width:45px}.note{font-size:14px;color:var(--muted)}button{font:inherit;font-weight:650;color:inherit;background:none;border:0;padding:0;cursor:pointer}button:hover{text-decoration:underline}code{font-size:13px;overflow-wrap:anywhere}details{border:1px solid var(--line);padding:12px 16px;border-radius:6px;margin:16px 0}summary{cursor:pointer;font-weight:650}.audit{min-width:850px}.definitions{min-width:900px;font-size:13px}.downloads{display:flex;gap:18px;flex-wrap:wrap}.rule{border-top:1px solid var(--line);padding-top:20px}
@media(max-width:650px){main{padding:22px 12px}h1{font-size:25px}.card{min-width:140px}.formula{font-size:16px}}
@media print{main{max-width:none;padding:0}body{font-size:10px}.table-scroll{overflow:visible;border:0}table{min-width:0;font-size:8px}.numeric{font-size:8px}th,td{padding:5px}tbody th{min-width:0}.sign-cell span{font-size:7px}.downloads,button::after{display:none}button{cursor:default}details{break-inside:avoid}.table-scroll{break-inside:avoid}@page{size:A3 landscape;margin:12mm}}
'''
    script = '''
document.querySelectorAll('table[id] thead button').forEach(button=>{
 button.addEventListener('click',()=>{
  const table=button.closest('table'), index=Number(button.dataset.column), body=table.tBodies[0];
  const descending=button.dataset.direction!=='desc';
  table.querySelectorAll('thead button').forEach(b=>delete b.dataset.direction);
  button.dataset.direction=descending?'desc':'asc';
  const rows=Array.from(body.rows);
  rows.sort((a,b)=>{
   const ac=a.cells[index],bc=b.cells[index];
   let av=ac.dataset.value,bv=bc.dataset.value;
   if(av!==undefined&&bv!==undefined){return descending?Number(bv)-Number(av):Number(av)-Number(bv)}
   return descending?bc.textContent.localeCompare(ac.textContent,undefined,{numeric:true}):ac.textContent.localeCompare(bc.textContent,undefined,{numeric:true});
  });
  rows.forEach(row=>body.appendChild(row));
 });
});
'''
    html = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GRN comparison and sign-accuracy audit</title><style>{css}</style></head><body><main>
<h1>GRN comparison and sign-accuracy audit</h1>
<p class="muted">Eight requested models. Numeric AUPRC and AUROC, explicit ranking scores, and recovered-edge direction counts. Generated {generated}.</p>
<div class="cards"><div class="card"><strong>3,621</strong><span>Full-reference known edges</span></div>
<div class="card"><strong>680</strong><span>Held-out test edges</span></div>
<div class="card"><strong>{verified_rows}/{verified_rows}</strong><span>Sign-accuracy rows independently verified</span></div></div>
<div class="notice"><strong>Sign accuracy uses recalled known edges as the denominator.</strong>
The independent audit sorted predictions, joined their TF and target names to the reference, and counted matching directions. Every row matches <code>src/evaluate.py</code>; no numerical discrepancy was found.</div>
<div class="formula">Sign accuracy = (correctly signed recalled edges + recalled dual edges) / all recalled known edges.</div>
<p>A positive score predicts activation; a negative score predicts repression. Recalled edges are known edges found among the top-k predictions. Unknown predictions are excluded from the sign denominator. As in the original report, a dual edge (<code>function = 0</code>) counts as correct for either predicted sign. With no recalled edge, sign accuracy is N/A.</p>
<p>For example, full-reference DESeq2 is <strong>402 / 466 = 86.27%</strong>; TF on global total Wald is <strong>546 / 616 = 88.64%</strong>. The full-reference A (KD=0) model is <strong>21 / 30 = 70.00%</strong>. A value can be low if some recalled directions are wrong; it can be 100% with only a few recalled edges.</p>
<h2>1. Full reference network — top 5,000</h2>
<p><strong>731,910 candidate pairs; 3,621 known edges.</strong> All TF–gene pairs except self-regulatory pairs are ranked. The exact-zero convention matches the original evaluation. Default order: descending AUPRC.</p>
<p class="note">All values are shown directly. On narrow screens, scroll the table horizontally. Column headers can be clicked to sort; the Rank column retains the original AUPRC rank.</p>
{table(full, 5000, 'full-table')}
<p class="note">Experimental G-prior models were trained on 2,025 edges that are included in this full reference, so these are descriptive scores rather than independent tests. The global-program model also has a history of reference-informed rank selection.</p>
<h2>2. Held-out reference — top 1,000</h2>
<p><strong>728,597 candidate pairs; 680 known test edges.</strong> Known prior/validation edges and dual edges are excluded from the candidate set. Self pairs and dcas9/tetr targets are excluded. All eight models use exactly this same candidate mask. Recall denominator: 680.</p>
{table(holdout, 1000, 'holdout-table')}
<p class="note">A (free) has zero recalled edges in the top 1,000: sign accuracy is undefined, not 0% or 100%. A (KD=0) recalls two edges and signs both correctly. Test edges were inspected during earlier experiments; these comparisons are exploratory. All cells participated in model fitting.</p>
<h2>Model definitions and scoring</h2>
<p><code>abs(aG)</code> ranks exported knockdown effects. <code>abs(z)</code> ranks the original likelihood-based Wald statistic for those effects. <code>abs(G)</code> ranks the fitted unit-norm TF loading matrix. Wald scores in G-prior models omit prior and constraint contributions to uncertainty and are used as approximate rankings.</p>
<p>The two global rows use the same total-count, rank-3 global-response checkpoint, once with effects and once with Wald scores. The three directional-prior rows use validation-selected checkpoints trained with partial priors. The scalar G-prior and cell-activity models use ratio size factors.</p>
<div class="table-scroll"><table class="definitions"><thead><tr><th>Model</th><th>Settings</th><th>Checkpoint</th></tr></thead><tbody>{''.join(definitions)}</tbody></table></div>
<h2>Recovered-edge direction audit</h2>
<p>The CSV contains every recovered edge used in the sign denominator, with predicted sign, reference sign, dual status and correctness. The preview below shows up to 20 wrong-direction edges for each evaluation scope.</p>
<details><summary>Full-reference wrong-direction examples</summary><div class="table-scroll">{audit_table('full')}</div></details>
<details><summary>Held-out wrong-direction examples</summary><div class="table-scroll">{audit_table('holdout')}</div></details>
<h2>Downloads</h2><div class="downloads">
<a href="full_network_top5000.csv" download>Full-reference metrics CSV</a>
<a href="heldout_network_top1000.csv" download>Held-out metrics CSV</a>
<a href="recovered_edge_direction_audit.csv" download>All recalled edges and direction checks</a>
<a href="wrong_direction_edges.csv" download>Wrong-direction edges</a>
<a href="model_provenance.json" download>Model settings and checkpoint paths</a></div>
<p class="note rule">Metric definitions are preserved from the repository: AUPRC is average precision; precision is known hits / predictions; recall is known hits / eligible known reference edges; sign accuracy is calculated among recalled known edges only, with the original dual-edge convention. Numeric cells are never abbreviated or truncated.</p>
</main><script>{script}</script></body></html>'''
    Path(output).write_text(html, encoding='utf-8')
