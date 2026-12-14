"""Add section bookmarks to the typeset PDF, preserve the reference links, bundle replay data."""
from pathlib import Path
from pypdf import PdfReader, PdfWriter
import re, zipfile
import hashlib, sys
here = Path(__file__).resolve().parent
root = here.parents[1]
temp = root/'tmp/pdfs/beamcontrol'
source = next(here.glob('基于神经HJB*.md'))
body = source.read_text(encoding='utf-8')
outdir = root/'output/pdf'
if '--symbols' in sys.argv:
    outdir = outdir/'公式释义版'
elif '--talk19' in sys.argv:
    outdir = outdir/'19页演讲版'
elif '--loops' in sys.argv:
    outdir = outdir/'控制框图版'
elif '--defense' in sys.argv:
    outdir = outdir/'现场答辩版'
outdir.mkdir(parents=True,exist_ok=True)
pdf = outdir/(source.stem+'.pdf' if '--symbols' in sys.argv else source.stem+'-统一训练版.pdf')
parts = body.split('<!-- page -->')
assert '数据复核中' not in body and '~~' not in body and '检验中。' not in body
src = PdfReader(temp/'main.pdf')
assert len(parts)==len(src.pages)
title = body.splitlines()[0][2:]
writer = PdfWriter(clone_from=src)
writer.add_metadata({'/Title':title,'/Author':'何才夫（Хэ Цайфу）','/Subject':'随机最优控制、离散时间 Bellman 递推与四吊点运输仿真',
                     '/Keywords':'HJB, MPC, stochastic control, flexible payload'})
bookmarks=[]
parent=None
for num,page in enumerate(parts):
    heads=re.findall(r'^(#{2,3}) (.+)$',page,flags=re.M)
    for lvl,txt in heads:
        if lvl=='##' and not re.match(r'^[A-D]\.',txt):
            parent=writer.add_outline_item(txt,num,is_open=False)
        elif lvl=='##' or re.match(r'^(?:[ABCD]|\d+)\.',txt):
            writer.add_outline_item(txt,num,parent=parent)
        else:continue
        bookmarks.append((num,txt))
writer.write(pdf)
check=PdfReader(pdf)
urls=[v.get_object()['/A']['/URI'] for p in check.pages for v in p.get('/Annots',[])
      if '/URI' in v.get_object().get('/A',{})]
assert set(urls)==set(re.findall(r'\]\((https:.+?)\)',body))
assert len(check.pages)==len(src.pages) and len(urls)==29
places = check.named_destinations
def internal_targets(page):
    return [check.get_destination_page_number(places[str(v.get_object()['/Dest'])])
            for v in page.annotations or [] if '/Dest' in v.get_object()]
ref_page = {}
back = {}
for i, part in enumerate(parts):
    for number in re.findall(r'^\[(\d+)\] ',part,re.M):
        ref_page[number] = i
        back[number] = []
for i, part in enumerate(parts):
    if i >= min(ref_page.values()):
        break
    numbers = [n for group in re.findall(r' \[(\d+(?:,\d+)*)\]',part) for n in group.split(',')]
    for n in numbers:
        back[n].append(i)
    assert internal_targets(check.pages[i]) == [ref_page[n] for n in numbers], i
for j in sorted(set(ref_page.values())):
    assert internal_targets(check.pages[j]) == [i for n,p in ref_page.items() if p == j for i in back[n]], j
assert all(back.values())
print('Checked references and two-way citation pairs',len(back),sum(map(len,back.values())))
for p1,p2 in zip(check.pages,src.pages):
    assert p1.get_contents().get_data()==p2.get_contents().get_data()
print('pages, bookmarks, links, bytes, sha256',len(parts),len(bookmarks),len(urls),
      pdf.stat().st_size,hashlib.sha256(pdf.read_bytes()).hexdigest())
if '--bundle' not in sys.argv:sys.exit(0)
pack=outdir/'beam-control-unified.zip'
with zipfile.ZipFile(pack,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    z.write(temp/'main.tex','main.tex')
    test = root/'results/windows_ryzen7h260_cpu/20261213_beam_logloss_n16_w80_i1000_v1'
    z.write(here/'check_logloss.py','check_logloss.py')
    for f in sorted(test.rglob('*')):
        if f.is_file() and not f.name.startswith('weights_'):
            z.write(f,Path('logloss')/f.relative_to(test))
    for f in ['beam_logloss.py','beam_logloss_replay.py','beam_logdims.py']:
        z.write(root/'experiments'/f,Path('experiments')/f)
    for f in ['check_unified.py','charts_log.py','control_loops.py']:
        z.write(here/f,f)
    for f in sorted((here/'unified').glob('*.*')):
        z.write(f,Path('unified')/f.name)
    dims = root/'results/windows_ryzen7h260_cpu/20261213_beam_logdims_w80_i400_v2'
    for f in sorted(dims.rglob('*.*')):
        if f.suffix == '.json' or f.name=='dual.npz' or f.parent.name=='primary':
            z.write(f,Path('logdims')/f.relative_to(dims))
    for f in sorted((root/'results/windows_ryzen7h260_cpu/20261213_beam_loghybrid_p4096_v1/trial/middle').glob('*.*')):
        z.write(f,Path('loghybrid')/f.name)
    # Table 6a is a separate replay; keep B1's original timing sample intact.
    trial = root/'results/windows_ryzen7h260_cpu/20261214_beam_loghybrid_terminals_p4096_v1/trial/middle'
    for f in sorted(trial.glob('*.*')):
        z.write(f,Path('terminals')/f.name)
    for f in ('lift_hybrid.py','lift_summary.py'):
        z.write(root/'experiments'/f,Path('experiments')/f)
    cert = root/'results/windows_ryzen7h260_cpu/20261213_lift_cert_s16_p4096_v1'
    for name in ('cov/run.json','tight33/run.json','mpc/run.json','report/paired.csv'):
        z.write(cert/name,Path('grid6')/name)
    for p in [source, here/'check.py', here/'check_logic.py',
              here/'引用索引.md', here/'复算补充.md',
              here/'README.md', here/'preamble.tex', here/'build.py',
              *sorted((here/'figures').glob('*.pdf')),
              *sorted((here/'figures').glob('*.png')),*sorted((here/'data').glob('*.*'))]:
        z.write(p,p.relative_to(here))
    z.write(root/'experiments/beam_budget_audit.py','beam_budget_audit.py')
    z.write(here/'charts.py','charts.py')
    z.write(root/'theory/beam_four_protocol.md','protocol/beam_four_protocol.md')
    # Include the path-level audit for the crossed comparison and threshold study.
    d = root/'results/windows_rtx5060laptop_cuda128'
    new, old = d/'20261213_beam_equal_v1', d/'20261213_beam_same_v1'
    z.write(root/'reproduction/check_rollouts.py', 'rollouts/check.py')
    for f in ['old/paired','old/fresh','test','fine','time','recheck']:
        for p in sorted((new/f).glob('*.csv')):
            z.write(p,Path('rollouts/data')/p.relative_to(d))
    for sub in (new/'old/paired',new/'old/fresh',new/'test',new/'fine',old/'paired',old/'fresh'):
        for p in sorted(sub.glob('part*/*.npz')):
            if old in p.parents and p.stem not in ['mpc_old_score','mpc_joint','joint']:
                continue
            z.write(p,Path('rollouts/data')/p.relative_to(d))
with zipfile.ZipFile(pack) as z:
    assert z.testzip() is None
    print('bundle, files, bytes',pack.name,len(z.namelist()),pack.stat().st_size)
