"""What chapter 14 promises: the shop is seeded, the registry refuses what the schema refuses,
tight schemas refuse every mistake the writer makes, clear messages say how to fix them, and a
page carries its count."""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from catalogue import catalogue  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from messages import registry as said  # noqa: E402
from repair import recover  # noqa: E402
from shop import CLEAR, PLAIN, shop, tools  # noqa: E402
from writer import calls  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    from s06_schema import TIGHT, registry  # noqa: E402
    from s08_size import list_page  # noqa: E402


def test_shop_is_seeded_and_tools_check_their_schemas():
    assert shop()[2][1042] == shop()[2][1042] and len(shop()[2]) == 200
    reg = ToolRegistry(tools(*shop(), CLEAR))
    assert set(PLAIN) == set(CLEAR) == set(reg.names())
    assert not reg.call("find_order", {"number": "1042"}).ok
    assert reg.call("find_order", {"number": 1042}).text().startswith("order 1042:")
    assert [t.effects for t in reg.tools].count("write") == 2


def test_tight_schemas_refuse_every_mistake():
    customers, stock, orders = shop()
    reg = registry(TIGHT, customers, stock, orders)
    for tool, args, wrong in calls(customers, stock, orders, rate=0.5):
        assert reg.call(tool, args).ok == (wrong is None)
    assert len(customers) == 29


def test_clear_messages_name_the_fix():
    customers, stock, orders = shop()
    reg = said("clear", customers, stock, orders)
    error = reg.call("change_city", {"name": "Alra", "city": "Bary"}).error
    assert "'Bary'" in error and "did you mean 'Bray'" in error
    assert recover(reg, "change_city", {"name": "Alra", "city": "Bary"}, error) == 1


def test_page_and_catalogue():
    assert list_page({"status": "pending"}).startswith("384 orders are pending")
    names = [t["name"] for t in catalogue()]
    assert len(names) == len(set(names)) == 100
