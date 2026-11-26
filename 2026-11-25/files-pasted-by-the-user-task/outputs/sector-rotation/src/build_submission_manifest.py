"""Inventory submission materials without copying or redistributing financial data."""
from pathlib import Path
import csv
import hashlib
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/final/submission_manifest.csv'

def main():
    files={}
    for folder in ['src','tests']:
        for p in (ROOT/folder).glob('*.py'):files[p]='Python source / verification'
    for pattern in ['requirements*.txt','README.md','SUBMISSION_CHECKLIST.md','reproduce_project.py']:
        for p in ROOT.glob(pattern):files[p]='Reproduction instructions / dependencies'
    for p in (ROOT/'results/final').rglob('*'):
        if p.is_file() and p.suffix in {'.csv','.json','.md','.pptx','.pdf','.png','.svg'} and p!=OUT and 'sources' not in p.parts:
            files[p]='Final academic deliverable / evidence'
    for p in (ROOT/'data/raw').glob('*'):
        if p.is_file():files[p]='Acquisition metadata' if p.suffix=='.json' else 'Conditional financial source data'
    for p in (ROOT/'data/processed').glob('*.csv'):files[p]='Conditional processed financial data'
    for folder in ['opportunity','risk']:
        for p in (ROOT/'results'/folder/'models').glob('*'):
            if p.is_file():files[p]='Conditional frozen model for exact reproduction'
    # Retain earlier result tables/configuration/provenance needed to trace the frozen experiment.
    for folder in ['baseline','features','opportunity','risk','risk_aware','robustness']:
        for p in (ROOT/'results'/folder).glob('*'):
            if p.is_file() and p.suffix in {'.csv','.json','.md'}:files[p]='Supporting frozen research record'
    # Post-Task 8 exploratory diagnostics, labelled separately from the frozen research records.
    for folder in ['diagnostic_low_volatility','diagnostic_market_benchmark']:
        for p in (ROOT/'results'/folder).glob('*'):
            if p.is_file() and p.suffix in {'.csv','.json','.md','.pptx','.pdf'}:files[p]='Exploratory post-evaluation diagnostic'
    with OUT.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['repository_path','purpose','submission_status','bytes','sha256']);writer.writeheader()
        for p,purpose in sorted(files.items()):
            writer.writerow({'repository_path':p.relative_to(ROOT).as_posix(),'purpose':purpose,'submission_status':'Confirm approved university transfer / redistribution process' if purpose.startswith('Conditional') else 'Prepared; include as appropriate to assignment','bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    print('Wrote',len(files),'inventory entries; no files distributed.')
if __name__=='__main__':main()
