from collections import Counter

from lab.tools import ToolRegistry
from lab.websim import web_tools
from webqa import make_web

web = make_web()  # invented companies and towns, every page under .example
print(f"{len(web.entities)} entities, {len(web.pages)} pages")
for name, n in sorted(Counter(p.publisher for p in web.pages.values()).items()):
    print(f"  {name:18} {n:3} pages")
tools = ToolRegistry(web_tools(web))  # search_web and fetch_page
question = web.questions(1, seed=1)[0]
result = tools.call("search_web", {"query": question.text})
print(question.text)
print(result.text())
print("source:", result.source)
