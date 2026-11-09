from s01_table import campaign
from s03_contract import KNOWN_BEFORE_THE_CALL
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def numbers_in(columns):
    return [c for c in columns if c != "job"]


def pipeline(columns, unknown="ignore"):
    prepare = ColumnTransformer([("numbers", StandardScaler(), numbers_in(columns)),
                                 ("job", OneHotEncoder(handle_unknown=unknown), ["job"])])
    return make_pipeline(prepare, LogisticRegression(max_iter=2000))


def auc(model, table, columns):
    return roc_auc_score(table["y"], model.predict_proba(table[columns])[:, 1])


if __name__ == "__main__":
    table = campaign()
    train, test = train_test_split(table, random_state=0)
    model = pipeline(KNOWN_BEFORE_THE_CALL).fit(train[KNOWN_BEFORE_THE_CALL], train["y"])
    print(f"contract columns, random split, AUC {auc(model, test, KNOWN_BEFORE_THE_CALL):.3f}")
