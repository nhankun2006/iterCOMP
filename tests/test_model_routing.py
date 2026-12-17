import unittest
from unittest.mock import Mock

from itercomp.data import parse_record
from itercomp.llm import Gemini
from itercomp.pipeline import run_example


class Retriever:
    def prepare(self, segments, **kwargs):
        return segments

    def rank(self, *args):
        return [0]

    def scores(self, *args):
        return [0.0, 1.0]

    def token_count(self, text):
        return len(text.split())


class ModelRoutingTests(unittest.TestCase):
    def test_itercomp_and_bridgecomp_route_controller_calls(self):
        example = parse_record({
            'id': '1', 'question': 'Where?', 'answer': 'Paris',
            'paragraphs': [{'title': 'A', 'paragraph_text': 'First.', 'is_supporting': True},
                           {'title': 'B', 'paragraph_text': 'Paris.', 'is_supporting': True}],
        }, 'musique')
        for method in ('itercomp', 'bridgecomp'):
            with self.subTest(method=method):
                llm = Gemini.__new__(Gemini)
                llm.controller_model = ('gemma-4-26b-a4b-it' if method == 'itercomp'
                                        else 'gemini-3.5-flash-lite')
                llm.reader_model = 'gemini-3.5-flash-lite'
                llm.usage = dict(calls=0, input_tokens=0, output_tokens=0, thought_tokens=0)
                llm.last_generation_usage = None
                llm.gate = Mock(side_effect=[0.1, 0.9])
                if method == 'itercomp':
                    outputs = [{'answerable': False, 'follow_up_question': 'What next?'},
                               {'answerable': True, 'follow_up_question': ''}, {'answer': 'Paris'}]
                else:
                    outputs = [{'follow_up_question': 'What next?'}, {'answer': 'Paris'}]
                llm.generate = Mock(side_effect=outputs)
                run_example(example, method, llm, Retriever(), max_iterations=2)
                self.assertEqual([call.args[0] for call in llm.generate.call_args_list],
                                 [llm.controller_model] * (len(outputs) - 1) + [llm.reader_model])
                self.assertEqual(llm.gate.call_count, 2 if method == 'bridgecomp' else 0)
                self.assertEqual(llm.generate.call_count, len(outputs))


if __name__ == '__main__':
    unittest.main()
