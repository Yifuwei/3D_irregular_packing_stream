from full import ROOT, HERE, TABLE, inputs, instance, csv
import tarfile
paths={TABLE,ROOT/'test/code_launcher.py',ROOT.parent/'LICENSE',ROOT.parent/'lib_requirements.txt',
       HERE/'worker.sh', HERE/'full.py', HERE/'README.md', *list((ROOT/'src').glob('*.py'))}
for row in csv.DictReader(TABLE.open(encoding='utf-8-sig')):
    paths.add(instance(row))
    paths.update(ROOT/'data'/p[0].removeprefix('../') for p in inputs(row)[1])
with tarfile.open(HERE/'table6_pool10.tar.gz','w:gz') as archive:
    for path in sorted(paths):
        archive.add(path,arcname='table6/'+path.relative_to(ROOT.parent).as_posix())
