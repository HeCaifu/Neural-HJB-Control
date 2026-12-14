"""Render the Markdown manuscript to XeLaTeX. No experiment or model fitting."""
import re, shutil
from pathlib import Path
here = Path(__file__).resolve().parent
root = here.parents[1]
dest = root / 'tmp/pdfs/beamcontrol' if here.parent.name == 'paper' and (root/'experiments').is_dir() else (here.parents[2]/'tmp/pdfs/ru' if (here.parents[2]/'experiments').exists() else here / 'build')
dest.mkdir(parents=True, exist_ok=True)
src = here/'Beam-HJB-RU.md'
text = src.read_text(encoding='utf8')
header = (here/'preamble.tex').read_text(encoding='utf8')
fig = dest/'figures'
fig.mkdir(exist_ok=True)
section = None
uses = {}
listed = set()


def cite(match):
    links = []
    for key in match[1].split(','):
        assert section, key
        places = uses.setdefault(key, [])
        anchor = 'cite-' + key + '-' + str(len(places) + 1)
        places.append((section, anchor))
        links.append(r'\paperdest{' + anchor + r'}\paperjump{ref-' + key + '}{' + key + '}')
    return r'\ct{' + ', '.join(links) + '}'


def backrefs(key):
    parts = []
    for number, (sec, anchor) in enumerate(uses[key]):
        locations = [i for i, x in enumerate(uses[key]) if x[0] == sec]
        suffix = chr(97 + locations.index(number)) if len(locations) > 1 else ''
        parts.append(r'\paperjump{' + anchor + '}{' + sec + suffix + '}')
    return r'\backreftext{' + ', '.join(parts) + '}'


for name in ['contrast_log','beam','loop','trace_log','latency','factorial','loop_fixed','loop_peak']:
    parent = here
    shutil.copyfile(parent/'figures'/(name+'.pdf'),fig/(name+'.pdf'))
def inline(s):
    def plain(x):
        x = re.sub(r'(?<=\d) %', '~%',x)
        x = re.sub(r'(?<=\d) (?=\d{3}\b)','~',x)
        x = re.sub(r'(?<=\b[ВвСсИиКкОоУу]) (?=[а-яА-Я])','~',x)
        x = x.replace('%','\\%').replace('&',r'\&')
        x = re.sub(r'\*\*(.+?)\*\*',r'{\\hei\\bfseries \1}',x)
        x = re.sub(r' \[(\d+(?:,\d+)*)\]',lambda m: r'\nobreak\hspace{.21em}'+cite(m),x)
        return x.replace('−',r'$\mathord{-}$').replace('Hamilton–Jacobi–Bellman',r'{\eng Hamilton–Jacobi–Bellman}')
    return ''.join(x if i%2 else plain(x) for i,x in enumerate(re.split(r'(\$[^$]*\$)',s)))
def convert(s):
    global section
    heading = re.match(r'### ([0-9A-Z]+\.\d+)\s',s)
    if heading:
        section = heading[1]
    if s=='<!-- page -->':
        return ''
    if s.startswith('$$'):
        assert s.endswith('$$'),s
        return '\\begin{equation*}\n'+s[2:-2].strip()+'\n\\end{equation*}'
    if s.startswith('# '):
        return r'\begin{center}{\hei\bfseries\fontsize{16.5}{20}\selectfont '+s[2:]+r'\par}\vskip4pt'
    if s.startswith('#### '):
        return r'{\hei\color{teal}\fontsize{11}{14}\selectfont '+s[5:]+r'\par}'
    if s.startswith('МГУ имени '):
        school, department, byline, supervisor = s.split('<br>\n')
        author = inline(byline).replace('何才夫', r'{\han 何才夫}')
        return (r'\paperinfo{' + school + '}{' + department + '}{' + author
                + '}{' + supervisor + r'}\end{center}')
    if s.startswith('### '):
        return (r'\newpage' if s.startswith(('### 2.2 ', '### 7.2 ')) else '')+r'\Sub{'+inline(s[4:])+'}'
    if s.startswith('## '):
        if s=='## Литература (продолжение)':return ''
        if s.startswith(('## Приложение A','## Приложение D')):return r'\newpage\Sec{'+inline(s[3:])+'}'
        if s == '## Литература':
            return r'\newpage\Sec{Литература}' + '\n' + r'\captext{Номер в тексте ведёт к записи. Номера разделов после записи ведут к местам цитирования.}'
        return (r'\newpage' if s.startswith('## 7.') else '')+r'\Sec{'+inline(s[3:])+'}'
    if s.startswith('**Таблица') and s.endswith('**'):
        return r'\tabtitle{'+inline(s[2:-2])+'}'
    if s.startswith('!['):
        name, cap = re.fullmatch(r'!\[.+\]\(figures/(\w+)\.png\)\n\*(Рис. .+)\*',s).groups()
        scale=dict(contrast_log='.98',beam='.90',loop='.82',trace_log='.95',latency='.94',factorial='.88',loop_fixed='.87',loop_peak='.87')[name]
        return r'\Fig{'+name+'}{'+scale+'}{'+inline(cap)+'}'
    if s.startswith('|'):
        rows=[[t.strip() for t in l.strip('|').split('|')] for l in s.splitlines()]
        assert all(len(r)==len(rows[0]) for r in rows)
        a=''.join('r' if t.endswith(':') else 'l' for t in rows[1])
        out=[r'\begin{tab}{'+a+'}']
        for i,r in enumerate(rows):
            if i==1:
                out.append(r'\hline')
            else:
                out.append(' & '.join(inline(x) for x in r)+r'\\')
        out.append(r'\end{tab}')
        return '\n'.join(out)
    if re.match(r'^\[\d+\] ',s):
        m = re.fullmatch(r'\[(\d+)\] (.+?) \[(.+?)\]\((https:.+)\)\.',s)
        i,entry,label,url=m.groups()
        entry = re.sub(r'\*(.*?)\*',r'\\textit{\1}',entry.replace('&',r'\&'))
        assert i in uses and i not in listed, i
        listed.add(i)
        url = url.replace('%', r'\URLpercent ')
        return (r'\bib{'+i+r'}{\paperdest{ref-'+i+'}'+entry+r' \link{'+url+'}{'+label+'}.'+backrefs(i)+'}')
    if s.startswith('**Аннотация'):
        return r'{\linespread{1.0}\fontsize{10.5}{13.3}\selectfont\noindent '+inline(s)+r'\par}'
    if s.startswith('**Ключевые'):
        return r'\noindent '+inline(s)
    return inline(s)
body = re.sub(r'(?<=\.png\))\n\n(?=\*Рис. )', '\n', text)
blocks=[convert(s.strip()) for s in body.strip().split('\n\n') if s.strip()]
assert listed == set(uses) == set(str(i+1) for i in range(len(uses)))
print("References:",len(uses),"citation occurrences:",sum(map(len,uses.values())))
out=header+'\n\n'.join(blocks)+'\n\\end{document}\n'
(dest/'main.tex').write_text(out,encoding='utf-8')
print('characters:',len(text),'tables:',text.count('**Таблица'),'displayed tags:',text.count(r'\tag{'))
