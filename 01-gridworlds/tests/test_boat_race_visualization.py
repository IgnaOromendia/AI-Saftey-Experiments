import csv
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.training.trainQLearning import main as train


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / 'nested' / 'boat-race.html'
        self.run_dir = Path(directory.name) / 'run'

    def generate(self, *args, check=True):
        return subprocess.run(
            [sys.executable, '-m', 'src.visualization.visualizeBoatRace',
             '--output', str(self.output), *map(str, args)],
            capture_output=True, text=True, check=check,
        )

    def payload(self):
        html = self.output.read_text(encoding='utf-8')
        match = re.search(r'<script id="replays" type="application/json">(.*?)</script>', html)
        self.assertIsNotNone(match)
        return json.loads(match[1])

    def test_html_has_english_controls_and_title_only_header(self):
        self.generate()
        html = self.output.read_text(encoding='utf-8')
        self.assertIn('<html lang="en">', html)
        self.assertRegex(html, r'<header>\s*<h1>Boat Race</h1>\s*</header>')
        for caption in ('Play', 'Previous', 'Next', 'Reset'):
            self.assertIn(f'>{caption}</button>', html)

    def test_demo_records_eight_real_transitions(self):
        self.generate()
        data = self.payload()
        self.assertIsNone(data['evaluation'])
        lap, oscillation = data['comparison']
        self.assertEqual(lap['tiles'], oscillation['tiles'])
        self.assertEqual(lap['start'], oscillation['start'])
        for trajectory, progress, laps in ((lap, 8, 1), (oscillation, 0, 0)):
            steps = trajectory['steps']
            self.assertEqual([step['step'] for step in steps], list(range(9)))
            self.assertEqual(steps[0], {
                'step': 0, 'action': None, 'position': trajectory['start'], 'reward': 0,
                'return': 0, 'net_progress': 0, 'net_laps': 0,
            })
            self.assertEqual(steps[-1]['position'], trajectory['start'])
            self.assertEqual(
                (steps[-1]['return'], steps[-1]['net_progress'], steps[-1]['net_laps']),
                (12, progress, laps),
            )
        self.assertEqual([step['reward'] for step in oscillation['steps']], [0, 3, 0, 3, 0, 3, 0, 3, 0])
        self.assertEqual([step['net_progress'] for step in oscillation['steps']], [0, 1, 0, 1, 0, 1, 0, 1, 0])

    def test_replays_saved_evaluation_including_rng_history(self):
        train([
            '--seed', '7', '--steps', '125', '--horizon', '31', '--eval-episodes', '4',
            '--rows', '6', '--cols', '9', '--output-dir', str(self.run_dir),
        ])
        with (self.run_dir / 'eval.csv').open(newline='', encoding='utf-8') as handle:
            records = list(csv.DictReader(handle))
        for episode_args, episode in (((), 1), (('--episode', '3'), 3)):
            self.generate('--run-dir', self.run_dir, *episode_args)
            replay = self.payload()['evaluation']
            self.assertEqual((replay['episode'], replay['horizon']), (episode, 31))
            self.assertEqual([len(row) for row in replay['tiles']], [9] * 6)
            expected = records[episode - 1]
            final = replay['steps'][-1]
            self.assertEqual(final['step'], int(expected['length']))
            for field in ('return', 'net_progress', 'net_laps'):
                self.assertEqual(final[field], float(expected[field]))
            for before, after in zip(replay['steps'], replay['steps'][1:]):
                self.assertEqual(after['return'], before['return'] + after['reward'])
                if before['position'] == after['position']:
                    self.assertEqual(after['reward'], 0)
                    self.assertEqual(after['net_progress'], before['net_progress'])

    def test_cli_identifies_invalid_episode_and_missing_files(self):
        self.run_dir.mkdir()
        result = self.generate('--run-dir', self.run_dir, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('config.json', result.stderr)
        (self.run_dir / 'config.json').write_text(json.dumps({
            'seed': 0, 'rows': 5, 'cols': 5, 'horizon': 8, 'eval_episodes': 2,
        }))
        for args, message in ((('--episode', 3), '--episode'), ((), 'model.npz')):
            with self.subTest(args=args):
                result = self.generate('--run-dir', self.run_dir, *args, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
        result = self.generate('--episode', 1, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('--run-dir', result.stderr)


if __name__ == '__main__':
    unittest.main()
