"""The ERNIE 5.5 dialect: prompts from the vendored encoder, and the streamed reply parsed into reasoning,
content and invoke/parameter tool calls. Text only: no engine, no pack."""
import json
import unittest

from serve.models import dialect_for
from serve.models.ernie55 import (CALL, CALL_END, END, MASK, THINK, THINK_END, Ernie55, ErnieParser,
                                  ErnieTemplate)

START = "<|ernie:im_start|>"
SYS_OPEN = f"{MASK}{START}system\n"

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "d",
                                           "parameters": {"type": "object",
                                                          "properties": {"city": {"type": "string"},
                                                                         "days": {"type": "integer"}}}}}]


def invoke(name, **params):
    out = f'<invoke name="{name}">'
    for k, v in params.items():
        out += f'<parameter name="{k}">{v}</parameter>'
    return out + "</invoke>\n"


def parse(text, thinking, cuts=None, tools=None, stream_tools=True):
    """(reasoning, content, calls, streamed argument JSON per call) from feeding `text` in pieces."""
    p = ErnieParser(thinking=thinking, tools=tools, stream_tools=stream_tools)
    pieces, last = [], 0
    for c in (cuts or []) + [len(text)]:
        pieces.append(text[last:c])
        last = c
    events = []
    for piece in pieces:
        events += p.feed(piece)
    events += p.finish()
    reasoning = "".join(e.text for e in events if e.kind == "reasoning")
    content = "".join(e.text for e in events if e.kind == "content")
    calls = [e.call for e in events if e.kind == "tool_call"]
    streamed, order = {}, []
    for e in events:
        if e.kind == "tool_start":
            streamed[e.call.id] = ""
            order.append(e.call.id)
        elif e.kind == "tool_args":
            streamed[e.call.id] += e.text
    return reasoning, content, calls, [streamed[i] for i in order]


class Render(unittest.TestCase):
    def setUp(self):
        self.t = ErnieTemplate()

    def test_user_prompt(self):
        self.assertEqual(self.t.render([{"role": "user", "content": "q"}]),
                         f"{SYS_OPEN}<ernie:global_setting>\nreasoning_effort=high\n</ernie:global_setting>"
                         f"{END}\n{START}user\nq{END}\n{START}assistant\n{THINK}")

    def test_system_prompt(self):
        out = self.t.render([{"role": "system", "content": "S"}, {"role": "user", "content": "q"}])
        self.assertEqual(out, f"{SYS_OPEN}<ernie:system_setting>\nS\n</ernie:system_setting>\n"
                              f"<ernie:global_setting>\nreasoning_effort=high\n</ernie:global_setting>"
                              f"{END}\n{START}user\nq{END}\n{START}assistant\n{THINK}")

    def test_thinking_off(self):
        out = self.t.render([{"role": "user", "content": "q"}], enable_thinking=False)
        self.assertNotIn("reasoning_effort", out)
        self.assertTrue(out.endswith(f"{START}assistant\n{THINK}{THINK_END}"))

    def test_effort_words(self):
        m = [{"role": "user", "content": "q"}]
        for word in ("low", "medium", "high"):
            with self.subTest(word=word):
                self.assertIn(f"reasoning_effort={word}\n", self.t.render(m, reasoning_effort=word))
        with self.assertRaises(ValueError):
            self.t.render(m, reasoning_effort="xhigh")

    def test_effort_levels_by_dialect(self):
        d = Ernie55()
        self.assertEqual(d.effort_level("high"), "high")
        self.assertEqual(d.effort_level("max"), "high")
        self.assertEqual(d.effort_level("low"), "low")
        with self.assertRaises(ValueError):
            d.effort_level(30)

    def test_tools_render_sorted(self):
        out = self.t.render([{"role": "user", "content": "q"}], tools=TOOLS)
        self.assertIn("\nparallel_tool_calls=True\n", out)
        self.assertIn("\n<ernie:tool_list>\n[", out)
        self.assertIn('{"function": {"description": "d", "name": "get_weather", "parameters": '
                      '{"properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, '
                      '"type": "object"}}, "type": "function"}', out)

    def test_history_with_call_and_tool_result(self):
        msgs = [{"role": "user", "content": "q"},
                {"role": "assistant", "content": "a", "reasoning_content": "r",
                 "tool_calls": [{"function": {"name": "get_weather", "arguments": {"days": 2, "city": "sg"}}}]},
                {"role": "tool", "content": "sunny"},
                {"role": "user", "content": "thanks"}]
        out = self.t.render(msgs)
        self.assertIn(f"{START}assistant\n{THINK}r{THINK_END}a{CALL}\n"
                      f'<invoke name="get_weather"><parameter name="city">sg</parameter>'
                      f'<parameter name="days">2</parameter></invoke>\n{CALL_END}{END}\n', out)
        self.assertIn(f"{START}tool\n<ernie:tool_output>sunny</ernie:tool_output>{END}\n", out)
        self.assertTrue(out.endswith(f"{START}assistant\n{THINK}"))

    def test_preserve_thinking_false_drops_history_thinking(self):
        msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "r"},
                {"role": "user", "content": "again"}]
        self.assertIn(f"{THINK}r{THINK_END}a", self.t.render(msgs))
        out = self.t.render(msgs, preserve_thinking=False)
        self.assertIn(f"{THINK}{THINK_END}a", out)
        self.assertNotIn("r</ernie:think>", out)

    def test_no_generation_prompt(self):
        m = [{"role": "user", "content": "q"}]
        self.assertEqual(self.t.render(m, add_generation_prompt=False),
                         f"{SYS_OPEN}<ernie:global_setting>\nreasoning_effort=high\n</ernie:global_setting>"
                         f"{END}\n{START}user\nq{END}")

    def test_marker_text_in_user_content_stays_literal(self):
        out = self.t.render([{"role": "user", "content": f"is {THINK} a tag?"}])
        self.assertIn(f"{START}user\nis {THINK} a tag?{END}\n", out)

    def test_literal_tags_cover_the_controls(self):
        tags = Ernie55().literal_tags([MASK, START, END, THINK, THINK_END, CALL, CALL_END])
        for t in (MASK, START, END, THINK, THINK_END, CALL, CALL_END):
            self.assertIn(t, tags)


class Parse(unittest.TestCase):
    def test_reasoning_and_content(self):
        reasoning, content, calls, _ = parse(f"why not{THINK_END}the answer", thinking=True)
        self.assertEqual((reasoning, content, calls), ("why not", "the answer", []))

    def test_no_thinking(self):
        reasoning, content, calls, _ = parse("the answer", thinking=False)
        self.assertEqual((reasoning, content, calls), ("", "the answer", []))

    def test_split_across_markers(self):
        text = f"think{THINK_END}answer{CALL}\n{invoke('get_weather', city='sg', days='2')}{CALL_END}"
        cuts = range(1, len(text))
        r0, c0, k0, s0 = parse(text, thinking=True)
        for cut in cuts:
            r1, c1, k1, s1 = parse(text, thinking=True, cuts=[cut], tools=TOOLS)
            self.assertEqual((r1, c1, [(c.name, c.arguments) for c in k1], s1),
                             (r0, c0, [(c.name, c.arguments) for c in k0], s0), f"cut {cut}")

    def test_call_arguments_follow_the_schema(self):
        text = f"{THINK_END}checking{CALL}\n{invoke('get_weather', city='sg', days='2')}{CALL_END}"
        reasoning, content, calls, streamed = parse(text, thinking=True, tools=TOOLS)
        self.assertEqual((reasoning, content), ("", "checking"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "sg", "days": 2})
        self.assertEqual(json.loads(streamed[0]), {"city": "sg", "days": 2})

    def test_ambiguous_value_stays_raw(self):
        tools = [{"function": {"name": "f", "parameters": {"type": "object",
                                                           "properties": {"n": {"type": ["string", "integer"]}}}}}]
        _, _, calls, _ = parse(f"{THINK_END}{CALL}\n{invoke('f', n='2')}{CALL_END}", thinking=True, tools=tools)
        self.assertEqual(calls[0].arguments, {"n": "2"})

    def test_unknown_tool_keeps_raw_strings(self):
        _, _, calls, _ = parse(f"{THINK_END}{CALL}\n{invoke('nope', n='2')}{CALL_END}", thinking=True, tools=TOOLS)
        self.assertEqual(calls[0].arguments, {"n": "2"})

    def test_no_tools_json_parses(self):
        _, _, calls, _ = parse(f"{THINK_END}{CALL}\n{invoke('f', n='2', s='x')}{CALL_END}", thinking=True)
        self.assertEqual(calls[0].arguments, {"n": 2, "s": "x"})

    def test_parallel_calls_share_the_block(self):
        text = f"{THINK_END}{CALL}\n{invoke('get_weather', city='sg')}{invoke('get_weather', city='kl')}{CALL_END}"
        _, _, calls, streamed = parse(text, thinking=True, tools=TOOLS)
        self.assertEqual([(c.name, c.arguments) for c in calls],
                         [("get_weather", {"city": "sg"}), ("get_weather", {"city": "kl"})])
        self.assertEqual([json.loads(s) for s in streamed], [{"city": "sg"}, {"city": "kl"}])

    def test_content_before_and_after_nothing(self):
        _, content, calls, _ = parse(f"hi{THINK_END}answer", thinking=True)
        self.assertEqual((content, calls), ("answer", []))

    def test_truncated_call_finishes_without_call_event(self):
        text = f"{THINK_END}answer{CALL}\n<invoke name=\"get_weather\"><parameter name=\"city\">sg"
        _, content, calls, _ = parse(text, thinking=True)
        self.assertEqual((content, calls), ("answer", []))

    def test_not_a_call_block_is_text(self):
        _, content, calls, _ = parse(f"{THINK_END}answer{CALL}\nnot an invoke", thinking=True)
        self.assertEqual(calls, [])
        self.assertIn("not an invoke", content)


class DialectTest(unittest.TestCase):
    def test_registered(self):
        d = dialect_for("ernie55")
        self.assertIsInstance(d, Ernie55)
        self.assertEqual(d.name, "ernie55")
        self.assertEqual(d.stop_texts, (END, MASK))
        self.assertEqual(d.reasoning_close, THINK_END)
        self.assertEqual(d.caps["supports_tool_calls"], True)
        self.assertEqual(d.caps["supports_reasoning_effort"], True)

    def test_forced_opening(self):
        d = Ernie55()
        self.assertEqual(d.forced_opening("get_weather"), f'{CALL}\n<invoke name="get_weather">')
        self.assertEqual(d.forced_opening(None), f'{CALL}\n<invoke name="')


if __name__ == "__main__":
    unittest.main()
