import re, sys, collections, json
from pathlib import Path
R=Path(__file__).resolve().parents[4]  # the one-course workspace
DROP=r"tikzpicture|omfigure|figure|table|tabular|exercise|problem|equation\*?|align\*?|gather\*?|multline\*?|center|circuitikz|proof|lstlisting|minted|strategyfile|predictorcard|dated|omsources|thebibliography"
MATH=re.compile(r"\$[^$\n]{1,40}\$")
def clean(tex):
    tex=re.sub(r"(?<!\\)%.*","",tex)
    tex=re.sub(rf"\\begin\{{({DROP})\}}.*?\\end\{{\1\}}","\n\n",tex,flags=re.S)
    tex=re.sub(r"\\\[.*?\\\]","\n\n",tex,flags=re.S)
    if "\\section{Exercises}" in tex: tex=tex[:tex.find("\\section{Exercises}")]
    tex=re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}",r"\1",tex)
    tex=re.sub(r"\\(?:index|label)\{[^{}]*\}","",tex)
    tex=re.sub(r"~?\(?\\[cC]ref\{[^{}]*\}\)?","",tex)
    tex=re.sub(r"\\qty\{([^{}]*)\}\{([^{}]*)\}",r"\1 \2",tex)
    tex=re.sub(r"\\(?:num|ce|unit|emph|textbf|textit|texttt|SI|si|textsc)\{([^{}]*)\}",r"\1",tex)
    tex=re.sub(r"\\(?:begin|end)\{[^{}]*\}(?:\[[^\]]*\])?","\n\n",tex)
    tex=re.sub(r"\\(?:chapter|section|subsection|paragraph)\*?\{[^{}]*\}","\n\n",tex)
    tex=re.sub(r"\\item\b(?:\[[^\]]*\])?"," ",tex)
    tex=tex.replace("``",'"').replace("''",'"').replace("---"," - ").replace("--","-").replace("~"," ").replace("\\,"," ").replace("\\%","%").replace("\\&","and")
    out=[]
    for para in re.split(r"\n\s*\n",tex):
        para=" ".join(para.split())
        nomath=MATH.sub("",para)
        if len(para)>=80 and not re.search(r"[\\${}_^&]",nomath) and para.isascii():
            out.append(para)
    return out
if __name__=="__main__":
    groups={}
    for repo in ['one-math-book','one-physics-book','one-biology-book','one-chemistry-book','one-earth-and-space-sciences-book','one-quant-book']:
        n=0; ps=[]
        for d in sorted((R/repo/'parts').iterdir()):
            if not d.is_dir() or d.name.startswith('interviews'): continue
            for tex in sorted(d.glob('[0-9]*.tex')):
                ps+=clean(tex.read_text(encoding='utf8'))
        groups[repo]=ps
        print(repo,len(ps),sum(len(p)+2 for p in ps))
    json.dump(groups,open('wide.json','w'))
    science=[p for r in groups if r!='one-quant-book' for p in groups[r]]
    open('wide_science.txt','w').write("\n\n".join(science)+"\n")
    allp=[p for r in groups for p in groups[r]]
    open('wide_all.txt','w').write("\n\n".join(allp)+"\n")
    print('science',sum(map(len,science)),'all',sum(map(len,allp)))
    import random
    random.seed(1)
    for p in random.sample(allp,4): print('---',p[:300])
