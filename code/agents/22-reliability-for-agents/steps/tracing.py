"""An agent trace: a span for every model call and tool call, each under the span of its step,
timed on the clock the run uses. The spans of a step are its model call and its tool calls."""
from contextlib import contextmanager


class Tracer:
    def __init__(self, clock):
        self.clock, self.spans, self.step = clock, [], 0

    @contextmanager
    def span(self, name, **attrs):
        start = self.clock.now()
        try:
            yield
        finally:
            self.spans.append({"name": name, "step": self.step, "start": start,
                               "end": self.clock.now(), **attrs})

    def policy(self, policy, seconds):
        """policy, each call a span named model; seconds(messages) is the model's time."""
        def traced(messages, schemas):
            self.step += 1
            with self.span("model", messages=len(messages)):
                self.clock.sleep(seconds(messages))
                return policy(messages, schemas)
        return traced

    def tool(self, tool):
        """tool, its call a span named tool:<name>."""
        fn = tool.fn

        def traced(args):
            with self.span(f"tool:{tool.name}", invoice=args.get("invoice")):
                return fn(args)
        tool.fn = traced
        return tool

    def steps(self):
        """One span a step, from the start of its first child to the end of its last."""
        by = {}
        for s in self.spans:
            by.setdefault(s["step"], []).append(s)
        return [{"name": "step", "step": k, "start": min(c["start"] for c in v),
                 "end": max(c["end"] for c in v), "children": v}
                for k, v in sorted(by.items())]
