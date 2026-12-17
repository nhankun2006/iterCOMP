import json
import tempfile
import unittest
from pathlib import Path

from itercomp.data import load_examples, parse_record, render
from itercomp.metrics import score
from itercomp.pipeline import adaptive_select, run_example
from itercomp.llm import Gemini
from itercomp.retriever import BGERetriever
from types import SimpleNamespace
from unittest.mock import Mock, patch


class FakeRetriever:
    def prepare(self, segments):
        return segments

    def rank(self, question, prepared, weight, percentile):
        return [1] if question == 'Where was B born?' else [0]

    def token_count(self, text):
        return len(text.split())


class FakeGemini:
    def __init__(self):
        self.usage = dict(calls=0, input_tokens=0, output_tokens=0, thought_tokens=0)
        self.judgments = 0

    def judge(self, question, context):
        self.usage['calls'] += 1
        self.judgments += 1
        return {'answerable': self.judgments > 1, 'follow_up_question': 'Where was B born?' if self.judgments == 1 else ''}

    def answer(self, question, context):
        self.usage['calls'] += 1
        return 'Paris'


def fixture():
    return {'id': 'id', 'question': 'Where was the author of A born?', 'answer': 'Paris',
            'answer_aliases': ['City of Paris'], 'question_decomposition': [{}, {}],
            'paragraphs': [{'title': 'A', 'paragraph_text': 'A was written by B.', 'is_supporting': True},
                           {'title': 'B', 'paragraph_text': 'B was born in Paris.', 'is_supporting': True},
                           {'title': 'C', 'paragraph_text': 'C is unrelated.', 'is_supporting': False}]}


class PipelineTests(unittest.TestCase):
    def test_gemini_client_uses_v1beta_for_decisions(self):
        with patch('google.genai.Client') as client:
            Gemini('test-key', 'controller', 'reader')
        client.assert_called_once_with(api_key='test-key', http_options={'api_version': 'v1beta'})

    def test_bridge_gate_and_accumulation(self):
        class Retriever(FakeRetriever):
            def prepare(self, segments, anchored=False):
                self.anchored = anchored
                return segments
            def scores(self, query, prepared, weight):
                return [0.1, 0.9, 0.2]

        class LLM(FakeGemini):
            def gate(self, question, context):
                self.usage['calls'] += 1
                return 0.9 if 'Paris' in context else 0.1
            def follow_up(self, question, context):
                self.usage['calls'] += 1
                return 'Where was B born?'

        retriever = Retriever()
        result = run_example(parse_record(fixture(), 'musique'), 'bridgecomp', LLM(), retriever)
        self.assertTrue(retriever.anchored)
        self.assertEqual([s['title'] for s in result['selected']], ['A', 'B', 'C'])
        self.assertEqual([t['new_candidates'] for t in result['trace']], [1, 2])
        self.assertEqual(result['trace'][-1]['stop_reason'], 'gate_sufficient')
        self.assertEqual(result['usage']['calls'], 4)

    def test_bridge_no_follow_up_after_last_round(self):
        llm = FakeGemini()
        llm.gate = Mock(return_value=0.1)
        llm.follow_up = Mock(side_effect=AssertionError('unnecessary call'))
        retriever = FakeRetriever()
        retriever.prepare = Mock(return_value=[])
        result = run_example(parse_record(fixture(), 'musique'), 'bridgecomp', llm, retriever, max_iterations=1)
        self.assertEqual(result['trace'][-1]['stop_reason'], 'max_iterations')
        llm.follow_up.assert_not_called()

    def test_adaptive_selection_bounds_and_ties(self):
        self.assertEqual(adaptive_select([1, 1, 1, 1], {0})[0], [1, 2, 3])
        self.assertEqual(adaptive_select(list(range(10)), set(), alpha=0)[0], [9, 8, 7, 6, 5])
        self.assertEqual(adaptive_select([1], {0}), ([], None))
        self.assertEqual(adaptive_select([1, 2], {0})[0], [1])

    def test_title_anchoring_and_missing_title(self):
        retriever = BGERetriever.__new__(BGERetriever)
        retriever.encode = Mock(side_effect=lambda texts: texts)
        example = parse_record(fixture(), 'musique')
        self.assertEqual(retriever.prepare(example.segments, anchored=True)[0], '[A] A was written by B.')
        from itercomp.data import Segment
        self.assertEqual(retriever.prepare([Segment(0, 0, '', 'Text.', False)], anchored=True), ['Text.'])

    def test_decision_api_usage_and_probability(self):
        llm = Gemini.__new__(Gemini)
        llm.gate_model, llm.retries = 'gemini-decision-2', 0
        llm.usage = dict(calls=0, input_tokens=0, output_tokens=0, thought_tokens=0)
        response = SimpleNamespace(answers={'sufficient': SimpleNamespace(noul=0.8)},
                                   usage=SimpleNamespace(total_input_tokens=20, total_output_tokens=0, total_thought_tokens=0))
        llm.client = SimpleNamespace(decisions=SimpleNamespace(create=Mock(return_value=response)))
        self.assertEqual(llm.gate('Question?', 'Evidence'), 0.8)
        self.assertEqual(llm.usage['input_tokens'], 20)
        self.assertEqual(llm.client.decisions.create.call_args.kwargs['model'], 'gemini-decision-2')

    def test_reader_usage_excludes_controller_calls(self):
        llm = Gemini.__new__(Gemini)
        llm.reader_model, llm.controller_model, llm.temperature, llm.retries = 'reader', 'controller', 0, 0
        llm.usage = dict(calls=0, input_tokens=0, output_tokens=0, thought_tokens=0)
        llm.types = SimpleNamespace(GenerateContentConfig=lambda **kwargs: kwargs)
        def response(text, tokens):
            return SimpleNamespace(text=text, usage_metadata=SimpleNamespace(
                prompt_token_count=tokens, candidates_token_count=2, thoughts_token_count=0))
        llm.client = SimpleNamespace(models=SimpleNamespace(generate_content=Mock(side_effect=[
            response('{"answerable": true, "follow_up_question": ""}', 90),
            response('{"answer": "Paris"}', 30)])))
        result = run_example(parse_record(fixture(), 'musique'), 'itercomp', llm, FakeRetriever())
        self.assertEqual(result['usage']['input_tokens'], 120)
        self.assertEqual(result['reader_usage']['input_tokens'], 30)

    def test_reader_token_comparison_requires_matching_examples(self):
        from scripts.evaluate import compare_reader_tokens
        config = {'dataset': 'vimqa', 'data_sha256': 'hash', 'reader_model': 'reader'}
        row = {'id': '1', 'question': '?', 'method': 'raw', 'config': config,
               'reader_usage': {'input_tokens': 100}}
        compressed = dict(row, method='single', reader_usage={'input_tokens': 40})
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / 'raw.jsonl'
            result = Path(directory) / 'result.jsonl'
            raw.write_text(json.dumps(row) + '\n')
            result.write_text(json.dumps(compressed) + '\n')
            self.assertEqual(compare_reader_tokens(result, raw)['reader_input_reduction_percent'], 60)
            result.write_text(json.dumps(dict(compressed, id='2')) + '\n')
            with self.assertRaises(ValueError):
                compare_reader_tokens(result, raw)

    def test_iterative_accumulation_and_early_stop(self):
        example = parse_record(fixture(), 'musique')
        result = run_example(example, 'itercomp', FakeGemini(), FakeRetriever())
        self.assertEqual(result['answer'], 'Paris')
        self.assertEqual(result['f1'], 1)
        self.assertEqual(len(result['trace']), 2)
        self.assertEqual([x['title'] for x in result['selected']], ['A', 'B'])
        self.assertEqual(result['usage']['calls'], 3)
        self.assertLess(result['compression_ratio'], 1)

    def test_oracle_uses_entire_supporting_documents(self):
        record = {'_id': 'a', 'question': '?', 'answer': 'Paris',
                  'context': [['A', ['First.', 'Second.']], ['B', ['Third.']]],
                  'supporting_facts': [['A', 0]]}
        example = parse_record(record, 'hotpotqa')
        result = run_example(example, 'oracle', FakeGemini(), FakeRetriever())
        self.assertEqual(len(result['selected']), 2)
        self.assertIn('Second.', render(example.segments))

    def test_metrics_and_aliases(self):
        self.assertEqual(score('The Paris!', ['Paris']), (1, 1))
        self.assertEqual(score('no', ['no answer']), (0, 0))
        self.assertEqual(score('City of Paris', ['Paris', 'City of Paris']), (1, 1))

    def test_jsonl_and_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.jsonl'
            rows = [dict(fixture(), id=str(i)) for i in range(10)]
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            one = load_examples(path, 'musique', limit=3, sample=True)
            two = load_examples(path, 'musique', limit=3, sample=True)
            self.assertEqual([x.id for x in one], [x.id for x in two])
            self.assertEqual(len(one), 3)

    def test_vimqa_parquet_and_oracle(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        record = {'id': 'vi-1', 'question': 'Ai?', 'answer': 'An', 'type': 'bridge',
                  'context': {'title': ['A', 'B'], 'sentences': [['Câu hỗ trợ.', 'Câu khác.'], ['Không liên quan.']]},
                  'supporting_facts': {'title': ['A'], 'sent_id': [0]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.parquet'
            pq.write_table(pa.Table.from_pylist([record]), path)
            example = load_examples(path, 'vimqa')[0]
        self.assertEqual((example.id, example.answers), ('vi-1', ['An']))
        self.assertEqual([s.supporting for s in example.segments], [True, True, False])
        result = run_example(example, 'oracle', FakeGemini(), FakeRetriever())
        self.assertEqual([s['text'] for s in result['selected']], ['Câu hỗ trợ.', 'Câu khác.'])


if __name__ == '__main__':
    unittest.main()
