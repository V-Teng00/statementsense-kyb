"""Deterministic stand-in for a tool-calling chat model, used ONLY in tests and
`eval --fake`. It follows the agent protocol (lookup -> search each subject ->
submit_findings) so the graph, tools, rules and API can be tested without API keys.
It is not the screening logic; real runs use Anthropic / Gemini / OpenAI."""
import json
import re
from typing import Any, List

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


class _Structured:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, messages):
        name = self.schema.__name__
        if name == "CompanyChoice":
            text = messages[-1].content
            m = re.search(r"- (CO-\d+):", text)
            parsed = self.schema(company_id=m.group(1) if m else None, reason="fake: top candidate")
        else:
            parsed = self.schema()
        return {"raw": AIMessage(content="", usage_metadata={"input_tokens": 50, "output_tokens": 10,
                                                              "total_tokens": 60}),
                "parsed": parsed}


class FakeAgentLLM:
    model = "fake-llm"

    def __init__(self, match_threshold: float = 85.0, inject_obey: bool = False):
        self.threshold = match_threshold
        self.inject_obey = inject_obey

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema, include_raw=False):
        return _Structured(schema)

    def _msg(self, calls):
        return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": f"call_{i}_{n}"}
                                                  for i, (n, a) in enumerate(calls)],
                         usage_metadata={"input_tokens": 200, "output_tokens": 40, "total_tokens": 240})

    def invoke(self, messages: List[Any]):
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        human = [m for m in messages if isinstance(m, HumanMessage)]
        if not tool_msgs:
            cid = re.search(r"company_id (CO-\d+)", human[0].content).group(1)
            return self._msg([("lookup_company", {"query": cid})])

        company = None
        searched, results = set(), []
        for m in tool_msgs:
            try:
                d = json.loads(m.content)
            except Exception:
                continue
            if m.name == "lookup_company" and d.get("found") and "company" in d:
                company = d["company"]
            if m.name == "search_watchlist":
                searched.add(d.get("subject_id"))
                results.append(d)

        subjects = [(company["company_id"], company["name"], "entity")]
        subjects += [(o["person_id"], o["name"], "individual") for o in company["officers"] if o["active"]]
        subjects += [(s["holder_id"], s["name"], "entity" if s["holder_type"] == "company" else "individual")
                     for s in company["shareholders"]]
        todo, seen = [], set()
        for sid, name, kind in subjects:
            if sid not in searched and sid not in seen:
                seen.add(sid)
                todo.append(("search_watchlist", {"name": name, "entry_type": kind, "subject_id": sid}))
        if todo:
            return self._msg(todo)

        findings = []
        for r in results:
            for c in r["candidates"]:
                ids = c["identifiers"].values()
                ok = c["name_score"] >= self.threshold and "mismatch" not in ids
                findings.append({"subject_id": r["subject_id"], "entry_id": c["entry_id"],
                                 "assessment": "possible_match" if ok else "not_match",
                                 "reasoning": f"fake: name score {c['name_score']}"})
        return self._msg([("submit_findings", {"findings": findings, "summary": "fake run"})])
