"""Record a small, self-contained evidence archive of the SAT fits and coloring probes."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import csv
root=Path('.')
chosen=[]
for p in sorted(root.iterdir()):
    if p.is_dir():continue
    if p.suffix=='.py' and p.name not in ('inspect_page.py','note_edit.py','sync_note.py'):chosen.append(p)
    if p.suffix in ('.json','.csv','.svg','.md','.txt') and p.name not in ('color-choices.csv','manifest.txt'):chosen.append(p)
for directory in ['runs','scores']:
    chosen.extend(sorted(p for p in Path(directory).rglob('*') if p.suffix in ('.csv','.log','.pt')))
assert sum(x.suffix=='.pt' for x in chosen)==18*7
assert sum(x.name=='scores.csv' for x in chosen)==18
assert sum('checkpoint' in x.name and x.suffix=='.csv' for x in chosen)==90
manifest=''.join(f'{sha256(p.read_bytes()).hexdigest()}  {p}\n' for p in chosen)
Path('manifest.txt').write_text(manifest)
with ZipFile('evidence.zip','w',compression=ZIP_DEFLATED,compresslevel=6) as z:
    for f in chosen+[Path('manifest.txt')]:z.write(f)
with ZipFile('evidence.zip') as z:
    assert z.testzip() is None
    print(len(z.namelist()),'entries. All CRCs matched.')
