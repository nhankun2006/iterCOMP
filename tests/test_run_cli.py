import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import run


class ReaderModelTests(unittest.TestCase):
    def test_controller_selection_and_resume_guard(self):
        for method, environment, expected in [
            ('itercomp', {'GEMINI_CONTROLLER_MODEL': 'bridge-model'}, 'gemma-4-26b-a4b-it'),
            ('itercomp', {'ITERCOMP_CONTROLLER_MODEL': 'custom-model'}, 'custom-model'),
            ('bridgecomp', {'ITERCOMP_CONTROLLER_MODEL': 'custom-model',
                            'GEMINI_CONTROLLER_MODEL': 'legacy-model'}, 'gemma-4-26b-a4b-it'),
            ('bridgecomp', {'BRIDGECOMP_CONTROLLER_MODEL': 'custom-bridge-model'}, 'custom-bridge-model'),
        ]:
            with self.subTest(method=method, environment=environment), tempfile.TemporaryDirectory() as directory:
                data = Path(directory) / 'data.jsonl'
                output = Path(directory) / 'results.jsonl'
                data.write_text('{}\n', encoding='utf-8')
                args = ['run.py', '--dataset', 'musique', '--data', str(data), '--output', str(output),
                        '--method', method]
                with patch.object(run.sys, 'argv', args), patch.object(run, 'load_dotenv'), \
                     patch.dict(os.environ, {'GEMINI_API_KEY': 'test', **environment}, clear=True), \
                     patch.object(run, 'load_examples', return_value=[SimpleNamespace(id='1')]), \
                     patch.object(run, 'Gemini') as llm, patch.object(run, 'BGERetriever'), \
                     patch.object(run, 'run_example', return_value={'id': '1'}):
                    run.main()
                    self.assertEqual(llm.call_args.args[1], expected)
                    self.assertEqual(json.loads(output.read_text())['config']['controller_model'], expected)
                    os.environ['ITERCOMP_CONTROLLER_MODEL' if method == 'itercomp' else 'BRIDGECOMP_CONTROLLER_MODEL'] = 'changed'
                    with patch.object(run.sys, 'argv', args + ['--resume']), self.assertRaises(SystemExit):
                        run.main()

    def test_reader_override_is_saved_in_results(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / 'data.jsonl'
            output = Path(directory) / 'results.jsonl'
            data.write_text('{}\n', encoding='utf-8')
            args = ['run.py', '--dataset', 'musique', '--data', str(data), '--output', str(output),
                    '--reader-model', 'gemini-3.1-flash-lite']
            with patch.object(run.sys, 'argv', args), patch.object(run, 'load_dotenv'), \
                 patch.dict(os.environ, {'GEMINI_API_KEY': 'test', 'GEMINI_READER_MODEL': 'other-model'}), \
                 patch.object(run, 'load_examples', return_value=[SimpleNamespace(id='1')]), \
                 patch.object(run, 'Gemini') as llm, patch.object(run, 'BGERetriever'), \
                 patch.object(run, 'run_example', return_value={'id': '1'}):
                run.main()
            self.assertEqual(llm.call_args.args[2], 'gemini-3.1-flash-lite')
            self.assertEqual(json.loads(output.read_text())['config']['reader_model'], 'gemini-3.1-flash-lite')


if __name__ == '__main__':
    unittest.main()
