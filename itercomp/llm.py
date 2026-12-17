import json
import math
import random
import time


class Gemini:
    def __init__(self, api_key, controller_model, reader_model, temperature=0, retries=4,
                 gate_model='gemini-decision-2'):
        from google import genai
        from google.genai import types
        if not api_key:
            raise ValueError('Set GEMINI_API_KEY in .env or your environment.')
        # Decisions API requires v1beta; this client also serves controller and reader calls.
        self.client = genai.Client(api_key=api_key, http_options={'api_version': 'v1beta'})
        self.types = types
        self.controller_model = controller_model
        self.reader_model = reader_model
        self.gate_model = gate_model
        self.temperature = temperature
        self.retries = retries
        self.usage = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'thought_tokens': 0}
        self.last_reader_usage = None

    def gate(self, question, context):
        if not hasattr(self.client, 'decisions'):
            raise RuntimeError('BridgeCOMP requires Python 3.11+ and google-genai >= 3.2')
        for attempt in range(self.retries + 1):
            try:
                result = self.client.decisions.create(
                    model=self.gate_model, input=f'Question: {question}\nInformation:\n{context}',
                    questions={'sufficient': {'type': 'noul', 'instructions':
                        'Is the information alone sufficient to answer the question, including by '
                        'logically combining statements, without outside knowledge?'}})
                self.usage['calls'] += 1
                usage = result.usage
                if usage:
                    self.usage['input_tokens'] += usage.total_input_tokens or 0
                    self.usage['output_tokens'] += usage.total_output_tokens or 0
                    self.usage['thought_tokens'] += usage.total_thought_tokens or 0
                probability = result.answers['sufficient'].noul
                if not isinstance(probability, (int, float)) or not math.isfinite(probability) or not 0 <= probability <= 1:
                    raise ValueError('Invalid gate probability')
                return float(probability)
            except Exception as exc:
                code = getattr(exc, 'code', None) or getattr(exc, 'status_code', None)
                transient = code in (429, 500, 502, 503, 504) or isinstance(exc, (TimeoutError, ConnectionError))
                if not transient or attempt == self.retries:
                    raise
                time.sleep(min(60, 2 ** attempt + random.random()))

    def follow_up(self, question, context):
        schema = {'type': 'object', 'properties': {'follow_up_question': {'type': 'string'}},
                  'required': ['follow_up_question']}
        prompt = ('Given the Question and Information, write a specific follow-up question identifying '
                  'the most essential missing information needed to answer the original question. '
                  'Do not use outside knowledge.\n\n'
                  f'Question: {question}\nInformation:\n{context}')
        result = self.generate(self.controller_model, prompt, schema)
        if not isinstance(result.get('follow_up_question'), str):
            raise ValueError(f'Invalid follow-up output: {result}')
        return result['follow_up_question']

    def generate(self, model, prompt, schema):
        for attempt in range(self.retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=model, contents=prompt,
                    config=self.types.GenerateContentConfig(temperature=self.temperature,
                        response_mime_type='application/json', response_json_schema=schema))
                self.usage['calls'] += 1
                usage = response.usage_metadata
                self.last_generation_usage = None
                if usage:
                    if usage.prompt_token_count is not None:
                        self.last_generation_usage = {
                            'input_tokens': usage.prompt_token_count,
                            'output_tokens': usage.candidates_token_count,
                            'thought_tokens': usage.thoughts_token_count,
                        }
                    self.usage['input_tokens'] += usage.prompt_token_count or 0
                    self.usage['output_tokens'] += usage.candidates_token_count or 0
                    self.usage['thought_tokens'] += usage.thoughts_token_count or 0
                if not response.text:
                    raise ValueError('Gemini returned an empty response')
                return json.loads(response.text)
            except Exception as exc:
                # Retry only quota and transient server/network failures.
                code = getattr(exc, 'code', None)
                transient = code in (429, 500, 502, 503, 504) or isinstance(exc, (TimeoutError, ConnectionError))
                if not transient or attempt == self.retries:
                    raise
                time.sleep(min(60, 2 ** attempt + random.random()))

    def judge(self, question, context):
        schema = {'type': 'object', 'properties': {'answerable': {'type': 'boolean'},
                  'follow_up_question': {'type': 'string'}}, 'required': ['answerable', 'follow_up_question']}
        prompt = ('Given the Question and Information, determine whether the Information alone is sufficient '
                  'to answer the Question, including by logically combining statements. If insufficient, '
                  'write a specific follow-up question identifying the most essential missing information. '
                  'If sufficient, leave follow_up_question empty. Do not use outside knowledge.\n\n'
                  f'Question: {question}\nInformation:\n{context}')
        result = self.generate(self.controller_model, prompt, schema)
        if not isinstance(result.get('answerable'), bool) or not isinstance(result.get('follow_up_question'), str):
            raise ValueError(f'Invalid controller output: {result}')
        return result

    def answer(self, question, context):
        schema = {'type': 'object', 'properties': {'answer': {'type': 'string'}}, 'required': ['answer']}
        prompt = ('Answer the question using only the information below. Give a short answer without explanation. '
                  'If the information is insufficient, respond with "unanswerable".\n\n'
                  f'Question: {question}\nInformation:\n{context}')
        result = self.generate(self.reader_model, prompt, schema)
        self.last_reader_usage = self.last_generation_usage
        if not isinstance(result.get('answer'), str):
            raise ValueError(f'Invalid reader output: {result}')
        return result['answer'].strip()
