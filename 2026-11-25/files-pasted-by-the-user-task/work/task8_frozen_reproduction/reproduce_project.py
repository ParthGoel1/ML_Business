"""Reproduce preserved experiments in a new isolated directory, never in place."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--use-local-data',action='store_true',help='Use preserved data vintage (default)')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--frozen-experiment',action='store_true',help='Reevaluate frozen pipelines; no model fitting or selection (default)')
    mode.add_argument('--full-rebuild',action='store_true',help='Rebuild preprocessing/features and rerun only the original prescribed experiments')
    parser.add_argument('--updated-data',action='store_true',help='Explicitly acquire current vintage in isolated copy; requires --full-rebuild')
    parser.add_argument('--run-tests',action='store_true')
    parser.add_argument('--build-presentation',action='store_true')
    parser.add_argument('--output-dir',type=Path,help='New directory; must not exist')
    args=parser.parse_args()
    if args.updated_data and not args.full_rebuild:parser.error('--updated-data requires --full-rebuild')
    if args.updated_data and args.use_local_data:parser.error('--updated-data conflicts with --use-local-data')
    target=(args.output_dir or ROOT.parent.parent/'work'/('reproduction-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))).resolve()
    if target.exists() or target==ROOT or ROOT in target.parents:parser.error('Use a new isolated directory outside the project')
    target.mkdir(parents=True)
    for directory in ['src','tests','data','results','notebooks']:
        shutil.copytree(ROOT/directory,target/directory,ignore=shutil.ignore_patterns('__pycache__','submission','*.zip') if directory=='results' else shutil.ignore_patterns('__pycache__'))
    for name in ['requirements.txt','requirements-lock.txt','requirements-final.txt','README.md','reproduce_project.py','SUBMISSION_CHECKLIST.md']:
        if (ROOT/name).exists():shutil.copy2(ROOT/name,target/name)
    logs=target/'reproduction_logs';logs.mkdir()
    env=os.environ.copy();env.update(MPLCONFIGDIR=str(logs/'mpl'),XDG_CACHE_HOME=str(logs/'cache'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    steps=[]
    def run(module,*arguments):
        cmd=[sys.executable,module,*arguments];name=f'{len(steps):02d}_{Path(module).stem}.log'
        with (logs/name).open('w') as stream:subprocess.run(cmd,cwd=target,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        steps.append(cmd);print('Completed',module,*arguments,flush=True)
    if args.updated_data:
        print('WARNING: updated data vintage may change all historical results.',flush=True)
        shutil.rmtree(target/'data/raw');run('src/download_data.py')
    if args.full_rebuild:
        run('src/preprocess_data.py');run('src/preprocess_data.py','--daily-factors-only')
        run('src/backtest.py');run('src/evaluation.py');run('src/build_ml_dataset.py')
        run('src/train_opportunity_models.py','--stage','train')
    run('src/train_opportunity_models.py','--stage','evaluate');run('src/opportunity_backtest.py')
    if args.full_rebuild:run('src/train_risk_models.py','--stage','train')
    run('src/train_risk_models.py','--stage','evaluate')
    if args.full_rebuild:run('src/risk_aware_selection.py','--stage','validate')
    run('src/risk_aware_selection.py','--stage','evaluate');run('src/robustness_analysis.py')
    run('src/consolidate_project.py')
    if args.build_presentation:run('src/build_final_presentation.py')
    if args.run_tests:
        with (logs/'tests.log').open('w') as stream:subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=target,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    # Verify numerical equivalence of authoritative results (timestamps/serialized bytes can differ).
    comparisons=[]
    import pandas as pd
    import numpy as np
    for relative in ['results/opportunity/evaluation_predictions.csv','results/risk/evaluation_predictions.csv','results/risk_aware/portfolio_performance.csv','results/robustness/bootstrap_confidence_intervals.csv','results/final/final_strategy_performance.csv']:
        before=pd.read_csv(ROOT/relative);after=pd.read_csv(target/relative)
        if not args.updated_data:
            pd.testing.assert_frame_equal(before,after,check_exact=False,rtol=1e-8,atol=1e-10)
        comparisons.append({'path':relative,'rows':len(after),'matches_preserved_vintage':not args.updated_data})
    receipt=dict(mode='full-rebuild' if args.full_rebuild else 'frozen-experiment',updated_data=args.updated_data,isolated_directory=str(target),steps=steps,comparisons=comparisons,tests_requested=args.run_tests)
    (logs/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('Verified isolated reproduction:',target)


if __name__=='__main__':main()
