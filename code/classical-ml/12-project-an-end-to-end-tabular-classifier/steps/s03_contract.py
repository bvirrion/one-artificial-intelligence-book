from s01_table import campaign

# The prediction contract, as code. A row is scored before the call is dialled.
KNOWN_BEFORE_THE_CALL = ["job", "age", "balance", "contacts", "pdays", "rate", "confidence"]
KNOWN_ONLY_AFTER = ["duration"]


def check_contract(columns):
    """Refuse to go on if a column outside the contract reaches the model."""
    outside = sorted(set(columns) - set(KNOWN_BEFORE_THE_CALL))
    if outside:
        raise ValueError(f"not known before the call: {outside}")


if __name__ == "__main__":
    table = campaign()
    check_contract(table[KNOWN_BEFORE_THE_CALL].columns)
    print("contract holds for", len(KNOWN_BEFORE_THE_CALL), "columns")
    try:
        check_contract(table.drop(columns="y").columns)
    except ValueError as e:
        print("refused:", e)
