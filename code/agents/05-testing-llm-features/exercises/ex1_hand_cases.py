"""Exercise 1: which prompt versions pass the ten hand cases and the manager's case?"""
from _load import S05
from feature import PROMPTS, case

if __name__ == "__main__":
    demo = next(case(i)[:2] for i in range(200, 400) if case(i)[2] == "dozens"
                and S05["extract"](case(i)[0]) != case(i)[1])
    for version in PROMPTS:
        try:
            S05["test_cases"](version, S05["CASES"] + [demo])
            print(f"{version}: all 11 hand cases pass")
        except AssertionError as err:
            print(f"{version}: fails {str(err).splitlines()[0]}")
