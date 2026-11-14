from evidence import RESULTS, all_runs, flat, write


def show(x):
    return f"{x:.6g}" if isinstance(x, float) else x


write(all_runs())
values = flat()
for path in sorted(RESULTS.glob("*.json")):
    keys = [k for k in values if k.startswith(path.stem + "/")]
    print(f"{path.name:<14}{len(keys):3} values, e.g. {keys[len(keys) // 2]} = "
          f"{show(values[keys[len(keys) // 2]])}")
for key in ("family/exact/share", "family/exact/share 90/0", "family/exact/share 90/1",
            "family/edit/share", "family/claim A", "family/by seed/3"):
    print(f"{key:<26}{show(values[key])}")
