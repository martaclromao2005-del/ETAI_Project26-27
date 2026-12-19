"""
Data loading and customer-table merge helpers.
Handles reading raw CSV datasets (`train.csv`, `test.csv`, `clientes.csv`) and joining
customer metadata without duplicating or dropping transaction rows.
"""
import pandas as pd


def load_data(train_path: str, test_path: str, clients_path: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loads historical train transactions, test transactions, and customer profile tables."""
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    df_clients = pd.read_csv(clients_path)
    return df_train, df_test, df_clients


def merge_clients(
    df: pd.DataFrame,
    clients: pd.DataFrame,
    customer_column: str = "customer_id",
    drop_client_columns: list = None,
) -> pd.DataFrame:
    """
    Performs a left join between transaction records and customer attributes (`clientes.csv`).
    Drops redundant columns specified in config (e.g. `street`) prior to merging. `validate="many_to_one"` stops
    the run if a customer appears twice in the customer table, instead of silently duplicating purchases.
    """
    clients_clean = clients.copy()
    if drop_client_columns:
        cols_to_drop = [c for c in drop_client_columns if c in clients_clean.columns]
        clients_clean = clients_clean.drop(columns=cols_to_drop)
    return df.merge(clients_clean, on=customer_column, how="left", validate="many_to_one")