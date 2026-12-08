"""
run_live.py: export the collected live data and run the live-data analysis.

    python run_live.py                 # uses TRAFFIC_CITY (default chennai)
    python run_live.py --city bangalore

Does not touch the Bangalore dataset or any of the paper's scripts.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COLLECTOR = os.path.join(HERE, 'traffic_collector')


def run(cmd, cwd, env):
    print('\n>>', ' '.join(cmd))
    if subprocess.call(cmd, cwd=cwd, env=env) != 0:
        sys.exit(f'step failed: {" ".join(cmd)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--city', default=os.environ.get('TRAFFIC_CITY', 'chennai'))
    ap.add_argument('--min-confidence', default='0.0',
                    help='drop TomTom readings below this confidence (0-1)')
    args = ap.parse_args()

    env = dict(os.environ, TRAFFIC_CITY=args.city)
    csv = os.path.join(HERE, f'{args.city.capitalize()}_traffic_live.csv')
    out = os.path.join(HERE, f'live_analysis_results_{args.city}')

    run([sys.executable, 'collector.py', '--status'], COLLECTOR, env)
    run([sys.executable, 'export.py', '--out', csv, '--min-confidence', args.min_confidence],
        COLLECTOR, env)
    run([sys.executable, 'live_analysis.py', '--data', csv, '--out', out], HERE, env)
    print(f'\nDone. CSV: {csv}\nResults: {out}')


if __name__ == '__main__':
    main()
