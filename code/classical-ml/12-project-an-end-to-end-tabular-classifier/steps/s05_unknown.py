from s01_table import campaign
from s03_contract import KNOWN_BEFORE_THE_CALL
from s04_pipeline import pipeline

table = campaign()
early, late = table.iloc[: len(table) // 2], table.iloc[len(table) // 2 :]
print("jobs seen only in the later rows:", sorted(set(late["job"]) - set(early["job"])))
model = pipeline(KNOWN_BEFORE_THE_CALL, unknown="error").fit(early[KNOWN_BEFORE_THE_CALL], early["y"])
model.predict_proba(late[KNOWN_BEFORE_THE_CALL])
