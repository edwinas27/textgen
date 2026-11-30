import unittest

from modules.tool_parsing import parse_tool_call


class ParseToolCallBehaviorTests(unittest.TestCase):
    def setUp(self):
        self.tool_names = ["get_weather", "get_forecast"]

    def test_returns_result_from_a_specialized_parser(self):
        call = {"type": "function", "function": {"name": "get_weather", "arguments": {}}}
        parser = lambda answer, tool_names: ([call], len("before "))

        calls, prefix = parse_tool_call("before tool call", self.tool_names, return_prefix=True, parsers=[parser])

        self.assertEqual(calls, [call])
        self.assertEqual(prefix, "before ")

    def test_falls_back_to_original_text_when_reasoning_extraction_is_empty(self):
        answer = ('<|channel|>analysis<|message|>thinking<|end|>'
                  '<|start|>assistant to=functions.get_weather<|channel|>commentary json'
                  '<|message|>{"city":"Riga"}')

        calls = parse_tool_call(answer, self.tool_names)

        self.assertEqual(calls[0]["function"]["arguments"], {"city": "Riga"})

    def test_parses_tagged_json_and_returns_prefix(self):
        answer = 'Here is the call: <tool_call>{"name":"get_weather","arguments":{"city":"Riga"}}</tool_call>'

        calls, prefix = parse_tool_call(answer, self.tool_names, return_prefix=True, parsers=[])

        self.assertEqual(prefix, 'Here is the call: ')
        self.assertEqual(calls, [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Riga"}}}])

    def test_parses_multiple_plain_json_calls(self):
        answer = ('{"name":"get_weather","arguments":{"city":"Riga"}}\n'
                  '{"name":"get_forecast","arguments":{"days":2}}')

        calls = parse_tool_call(answer, self.tool_names, parsers=[])

        self.assertEqual([call["function"]["name"] for call in calls], ["get_weather", "get_forecast"])
        self.assertEqual(calls[1]["function"]["arguments"], {"days": 2})

    def test_parses_json_code_fence(self):
        answer = '```json\n{"name":"get_weather","arguments":{"city":"Riga"}}\n```'

        calls = parse_tool_call(answer, self.tool_names, parsers=[])

        self.assertEqual(calls[0]["function"]["arguments"], {"city": "Riga"})

    def test_ignores_malformed_json(self):
        answer = '<tool_call>{"name":"get_weather",}</tool_call>'

        self.assertEqual(parse_tool_call(answer, self.tool_names, parsers=[]), [])

    def test_ignores_unknown_tool_names(self):
        answer = '<tool_call>{"name":"delete_everything","arguments":{}}</tool_call>'

        self.assertEqual(parse_tool_call(answer, self.tool_names, parsers=[]), [])


if __name__ == "__main__":
    unittest.main()
