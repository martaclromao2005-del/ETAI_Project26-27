"""
Data loading -- reads the raw CSV files and joins the optional customer table.
Nothing is cleaned or learned here: that is src/preprocessing.py's job.
"""
import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """Load a raw CSV file."""
    return pd.read_csv(path)


def merge_clients(df: pd.DataFrame, clients: pd.DataFrame, customer_column: str,
                  drop_client_columns: list = None) -> pd.DataFrame:
    """
    Left-joins the customer table (clientes.csv) onto the purchases via `customer_column`.

    Row-preserving by construction: `customer_id` is unique in the customer table, so a left join can
    neither add nor drop purchase rows (checked below -- the Kaggle test file needs one prediction per row).
    A customer missing from the table simply gets NaN in every client column.
    """
    clients = clients.drop(columns=[c for c in (drop_client_columns or []) if c in clients.columns])
    if clients[customer_column].duplicated().any():
        raise ValueError(f"`{customer_column}` is not unique in the customer table: the join would duplicate purchases.")
    out = df.merge(clients, on=customer_column, how="left", validate="many_to_one")
    if len(out) != len(df):
        raise ValueError("The customer join changed the number of rows.")
    return out  