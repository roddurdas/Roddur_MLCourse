"""Extract clearly marked reference assets; these are NOT recomputed results."""
from pathlib import Path
import base64
import json
import re
import shutil
import subprocess
from .settings import ROOT, dump, digest

def references(args):
    paper=Path(args.paper).resolve(); out=ROOT/'references'; out.mkdir(exist_ok=True)
    shutil.copy2(paper,out/'paper.pdf')
    subprocess.run(['pdftotext','-layout',str(paper),str(out/'paper.txt')],check=True)
    pages=out/'paper_pages'; pages.mkdir(exist_ok=True)
    subprocess.run(['pdftoppm','-r','100','-png',str(paper),str(pages/'page')],check=True)
    notebook=ROOT/'upstream/eval.ipynb'
    # Upstream notebook has one trailing comma; keep upstream file byte-identical.
    source=notebook.read_text()
    fixed=re.sub(r',\s*([\]}])',r'\1',source)
    n=json.loads(fixed)
    recovered=out/'upstream_notebook'; recovered.mkdir(exist_ok=True)
    (recovered/'eval_repaired.ipynb').write_text(json.dumps(n,indent=1)+'\n')
    index=[]
    for i,cell in enumerate(n['cells']):
        for j,output in enumerate(cell.get('outputs',[])):
            png=output.get('data',{}).get('image/png')
            if png:
                if isinstance(png,list): png=''.join(png)
                filename=f'cell_{i:02d}_{j:02d}.png'
                (recovered/filename).write_bytes(base64.b64decode(png))
                index.append(dict(file=filename,source_cell=i,description='Saved upstream output; not executed locally'))
    dump(recovered/'index.json',index)
    dump(out/'provenance.json',dict(paper_sha256=digest(paper),upstream_notebook_sha256=digest(notebook),
                                   notebook_repair='remove trailing commas for JSON parse; original retained'))
