"""The ERNIE 5.5 dialect: prompts from ERNIE's own encoder, `<ernie:think>` reasoning and invoke/parameter calls.

The call format follows the encoder (serve/models/ernie55_encoding.py) and the reference parser
(decoding_ernie.py in the model repo, Apache-2.0): a reply is optional reasoning ending in `</ernie:think>`,
the answer, then `<ernie:tool_call>` holding `<invoke name="N">` elements whose `<parameter name="P">` values
carry no type marker. A value is taken as JSON only when the tool's schema says it is not a string (or no
schema constrains it and it parses as non-string JSON); otherwise it stays the raw string, as the reference
parser's `argument_mode="raw"` reports it.
"""
from __future__ import annotations

import json
import re

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect
from serve.models import ernie55_encoding as enc

MASK = enc.MASK
START = enc.START
END = enc.END
THINK = enc.THINK
THINK_END = enc.THINK_END
CALL = enc.CALL
CALL_END = enc.CALL_END

INVOKE_HEAD = re.compile(r'^<invoke\s+name="([^"]*)">')
PARAM_HEAD = re.compile(r'^<parameter\s+name="([^"]*)">')
PARAM_END = "</parameter>"
INVOKE_END = "</invoke>"


class ErnieTemplate:
    """Renders messages with ERNIE's encoder, taking the same keyword arguments as the Jinja template."""

    source = "ernie55 encoder (serve/models/ernie55_encoding.py)"

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        kw = {}
        if kwargs.get("enable_thinking") is not None:
            kw["enable_thinking"] = kwargs["enable_thinking"]
        if kwargs.get("reasoning_effort"):
            kw["reasoning_effort"] = kwargs["reasoning_effort"]
        msgs = messages
        if kwargs.get("preserve_thinking") is False:
            msgs = [{k: v for k, v in m.items() if k not in ("thoughts", "reasoning_content")} for m in messages]
        return enc.render_chat(msgs, tools=tools, add_generation_prompt=add_generation_prompt, **kw).text


def _hold(text: str, tags: tuple[str, ...]) -> int:
    """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
    best = 0
    for tag in tags:
        for n in range(len(tag) - 1, best, -1):
            if text.endswith(tag[:n]):
                best = n
                break
    return best


def _candidates(raw: str) -> list:
    """The value's readings: the raw string, plus its JSON parse when that is not itself a string."""
    values = [raw]
    try:
        parsed = json.loads(raw)
    except ValueError:
        return values
    if not isinstance(parsed, str):
        values.append(parsed)
    return values


def _fits(value, schema) -> bool:
    """The value against a property schema's `type` (absent or unknown: it fits)."""
    if not isinstance(schema, dict):
        return True
    t = schema.get("type")
    if t is None:
        return True
    types = t if isinstance(t, list) else [t]
    for t in types:
        if t == "string" and isinstance(value, str):
            return True
        if t == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if t == "boolean" and isinstance(value, bool):
            return True
        if t == "object" and isinstance(value, dict):
            return True
        if t == "array" and isinstance(value, list):
            return True
        if t == "null" and value is None:
            return True
    return False


def _resolve_value(value: str, schema, has_schema: bool):
    """One parameter value typed by the tool's schema; an ambiguous or schema-breaking value keeps the raw
    string (the reference parser's `argument_mode="raw"`: the wire format has no type field, so a reading
    the schema does not pick is not invented). Without a schema, JSON when it parses as non-string JSON."""
    candidates = _candidates(value)
    if not has_schema:
        return candidates[-1] if len(candidates) == 2 else value
    fitting = [v for v in candidates if _fits(v, schema)]
    return fitting[0] if len(fitting) == 1 else value


class ErnieParser:
    """Incremental parser of the model's text. `state` is "reasoning", "content" or "call"; text is held back
    while it may still be the start of a marker."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.tools = tools
        self.stream_tools = stream_tools
        self.sub = "between"            # inside a call block: between | invoke | value
        self.call: ToolCall | None = None
        self.args: dict = {}
        self.first = True               # no argument written yet
        self.pname, self.pvalue = "", ""
        self.props = None               # the called tool's property schemas, when known
        self.calls_seen = False

    # ------------------------------------------------------------------ helpers
    def _args(self, out: list, piece: str) -> None:
        if piece and self.stream_tools:
            out.append(Event("tool_args", piece, call=self.call))

    def _end_call(self, out: list) -> None:
        self._args(out, "}")
        out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=self.args, id=self.call.id)))
        self.call = None

    # ------------------------------------------------------------------ text outside the call block
    def _reasoning(self, out: list) -> bool:
        """Advance reasoning; True when the state changed."""
        end = self.buf.find(THINK_END)
        if end >= 0:
            if end:
                out.append(Event("reasoning", self.buf[:end]))
            self.buf, self.state = self.buf[end + len(THINK_END):], "content"
            return True
        keep = _hold(self.buf, (THINK_END,))
        if len(self.buf) > keep:
            out.append(Event("reasoning", self.buf[:len(self.buf) - keep]))
            self.buf = self.buf[len(self.buf) - keep:]
        return False

    def _content(self, out: list) -> bool:
        calls = self.buf.find(CALL)
        if calls >= 0:
            text = self.buf[:calls].rstrip("\n")
            if text:
                out.append(Event("content", text))
            self.buf, self.state = self.buf[calls + len(CALL):], "call"
            return True
        keep = _hold(self.buf, (CALL,))
        if len(self.buf) > keep:
            out.append(Event("content", self.buf[:len(self.buf) - keep]))
            self.buf = self.buf[len(self.buf) - keep:]
        return False

    # ------------------------------------------------------------------ the call block
    def _call(self, out: list) -> bool:
        """Advance inside the call block; True when more may follow in the buffer."""
        if self.sub == "between":
            s = self.buf.lstrip()
            if s.startswith(CALL_END):
                self.buf, self.state, self.calls_seen = s[len(CALL_END):], "content", True
                return True
            m = INVOKE_HEAD.match(s)
            if m:
                self.call = ToolCall(name=m.group(1), arguments={})
                self.args, self.first, self.sub = {}, True, "invoke"
                self.props = {} if self.tools is not None else None   # unknown tool: values stay raw
                if self.tools is not None:
                    for tool in self.tools:
                        function = tool.get("function", tool)
                        if function.get("name") == self.call.name:
                            params = function.get("parameters")
                            self.props = params.get("properties", {}) if isinstance(params, dict) else {}
                            break
                self.buf = s[m.end():]
                if self.stream_tools:
                    out.append(Event("tool_start", call=self.call))
                self._args(out, "{")
                return True
            if s and not (CALL_END.startswith(s) or "<invoke".startswith(s) or
                          (s.startswith("<invoke") and ">" not in s)):
                self.buf, self.state = CALL + self.buf, "content"     # not a call block: it is text
                self.sub, self.calls_seen = "between", True
                out.append(Event("content", self.buf))
                self.buf = ""
            return False
        if self.sub == "invoke":
            s = self.buf.lstrip()
            if s.startswith(INVOKE_END):
                self.buf, self.sub = s[len(INVOKE_END):], "between"
                self._end_call(out)
                return True
            m = PARAM_HEAD.match(s)
            if m:
                self.pname, self.pvalue = m.group(1), ""
                self.buf, self.sub = s[m.end():], "value"
                return True
            return False                # a tag still arriving
        end = self.buf.find(PARAM_END)  # a value
        if end >= 0:
            self.pvalue += self.buf[:end]
            self._end_param(out, self.pvalue)
            self.buf, self.sub = self.buf[end + len(PARAM_END):], "invoke"
            return True
        keep = _hold(self.buf, (PARAM_END,))
        self.pvalue += self.buf[:len(self.buf) - keep]
        self.buf = self.buf[len(self.buf) - keep:]
        return False

    def _end_param(self, out: list, value: str) -> None:
        """Close one parameter: type its value and stream its JSON."""
        has_schema = self.props is not None
        resolved = _resolve_value(value, self.props.get(self.pname) if has_schema else None, has_schema)
        self.args[self.pname] = resolved
        self._args(out, ("" if self.first else ",") + json.dumps(self.pname, ensure_ascii=False) + ":" +
                   json.dumps(resolved, ensure_ascii=False))
        self.first = False

    # ------------------------------------------------------------------ interface
    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "reasoning":
                more = self._reasoning(out)
            elif self.state == "content":
                more = self._content(out)
            else:
                more = self._call(out)
            if not more:
                return out

    def finish(self) -> list[Event]:
        """End of generation: flush what is held. A call cut off mid-way is closed without a "tool_call"; text
        that was only the start of a marker is text."""
        out: list[Event] = []
        if self.state == "call":
            if self.call is not None:
                if self.sub == "value":
                    self.pvalue += self.buf
                    self._end_param(out, self.pvalue)
                self._args(out, "}")
                self.call = None
            elif self.buf.strip() and not self.calls_seen:
                out.append(Event("content", CALL + self.buf))
        elif self.buf:
            out.append(Event("reasoning" if self.state == "reasoning" else "content", self.buf))
        self.buf = ""
        return out


class Ernie55(Dialect):
    name = "ernie55"
    stop_texts = (END, MASK)                    # the reference parser also ends a reply on a stray MASK
    reasoning_close = THINK_END
    image_pad = "<|image@placeholder|>"
    image_start = "<image_start>"
    # the encoder: invoke/parameter calls with several invokes per block, effort low/medium/high, a system
    # message, and historical thinking kept unless thinking is off or preserve_thinking is false
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        """The frontend's level as the encoder names it: high or max are its "high"; it has no numeric scale."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium or high")
        return "high" if level in ("high", "max") else level

    def template(self, source):
        return ErnieTemplate()

    def parser(self, thinking, tools, stream_tools=True):
        return ErnieParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        head = f'{CALL}\n<invoke name="'
        return head + (f'{name}">' if name else "")
