"""
CSV to SQLite data loader for Fraud Transaction Dataset
"""

import os
import sqlite3
import pandas as pd
from datetime import datetime
from typing import Optional, Dict

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.config import CSV_PATH, SQLITE_DB_PATH, PROCESSED_DATA_DIR


def load_csv_to_sqlite(
    csv_path: str = CSV_PATH,
    db_path: str = SQLITE_DB_PATH,
    table_name: str = "transactions",
    chunk_size: int = 50000,
    sample_size: Optional[int] = None
) -> Dict:
    """
    Load fraud transaction CSV into SQLite database.
    
    Args:
        csv_path: Path to the CSV file
        db_path: Path for the SQLite database
        table_name: Name of the table to create
        chunk_size: Number of rows to process at once
        sample_size: If set, only load this many rows (for testing)
    
    Returns:
        Dictionary with loading statistics
    """
    # Check if CSV exists
    if not os.path.exists(csv_path):
        # Try alternative names
        alt_names = [
            "fraudTrain.csv",
            "fraud_transactions.csv", 
            "fraud_train.csv",
            "train.csv"
        ]
        csv_dir = os.path.dirname(csv_path)
        
        for alt in alt_names:
            alt_path = os.path.join(csv_dir, alt)
            if os.path.exists(alt_path):
                csv_path = alt_path
                break
        else:
            raise FileNotFoundError(
                f"CSV not found at {csv_path}. "
                f"Please download from Kaggle and place in {csv_dir}"
            )
    
    print(f"Loading CSV from: {csv_path}")
    print(f"Creating database at: {db_path}")
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    
    # Remove existing database
    if os.path.exists(db_path):
        os.remove(db_path)
        print("Removed existing database")
    
    conn = sqlite3.connect(db_path)
    
    stats = {
        'total_rows': 0,
        'fraud_count': 0,
        'legit_count': 0,
        'load_time': 0,
        'date_range': {'min': None, 'max': None}
    }
    
    start_time = datetime.now()
    
    # Read CSV
    if sample_size:
        df = pd.read_csv(csv_path, nrows=sample_size)
        chunks = [df]
        print(f"Loading sample of {sample_size} rows...")
    else:
        chunks = pd.read_csv(csv_path, chunksize=chunk_size)
        print("Loading full dataset in chunks...")
    
    first_chunk = True
    for i, chunk in enumerate(chunks):
        # Clean column names
        chunk.columns = chunk.columns.str.strip()
        
        # Update statistics
        stats['total_rows'] += len(chunk)
        stats['fraud_count'] += int(chunk['is_fraud'].sum())
        stats['legit_count'] += int((chunk['is_fraud'] == 0).sum())
        
        # Track date range
        date_col = 'trans_date_trans_time'
        if date_col in chunk.columns:
            chunk_min = chunk[date_col].min()
            chunk_max = chunk[date_col].max()
            if stats['date_range']['min'] is None or chunk_min < stats['date_range']['min']:
                stats['date_range']['min'] = chunk_min
            if stats['date_range']['max'] is None or chunk_max > stats['date_range']['max']:
                stats['date_range']['max'] = chunk_max
        
        # Write to SQLite
        chunk.to_sql(
            table_name,
            conn,
            if_exists='replace' if first_chunk else 'append',
            index=False
        )
        
        first_chunk = False
        print(f"  Chunk {i+1}: {stats['total_rows']:,} total rows loaded")
    
    # Create indexes
    print("Creating indexes...")
    cursor = conn.cursor()
    
    indexes = [
        f"CREATE INDEX IF NOT EXISTS idx_is_fraud ON {table_name}(is_fraud)",
        f"CREATE INDEX IF NOT EXISTS idx_category ON {table_name}(category)",
        f"CREATE INDEX IF NOT EXISTS idx_merchant ON {table_name}(merchant)",
        f"CREATE INDEX IF NOT EXISTS idx_trans_date ON {table_name}(trans_date_trans_time)",
        f"CREATE INDEX IF NOT EXISTS idx_state ON {table_name}(state)",
        f"CREATE INDEX IF NOT EXISTS idx_amt ON {table_name}(amt)",
    ]
    
    for idx_sql in indexes:
        try:
            cursor.execute(idx_sql)
        except sqlite3.Error as e:
            print(f"  Index warning: {e}")
    
    conn.commit()
    
    # Calculate final stats
    stats['load_time'] = (datetime.now() - start_time).total_seconds()
    stats['fraud_rate'] = (stats['fraud_count'] / stats['total_rows'] * 100) if stats['total_rows'] > 0 else 0
    
    # Get column info
    cursor.execute(f"PRAGMA table_info({table_name})")
    stats['columns'] = [row[1] for row in cursor.fetchall()]
    
    conn.close()
    
    # Print summary
    print("\n" + "=" * 50)
    print("DATA LOADING COMPLETE")
    print("=" * 50)
    print(f"Total rows:       {stats['total_rows']:,}")
    print(f"Fraud cases:      {stats['fraud_count']:,}")
    print(f"Legitimate:       {stats['legit_count']:,}")
    print(f"Fraud rate:       {stats['fraud_rate']:.2f}%")
    print(f"Date range:       {stats['date_range']['min']} to {stats['date_range']['max']}")
    print(f"Load time:        {stats['load_time']:.2f} seconds")
    print(f"Columns:          {len(stats['columns'])}")
    print("=" * 50)
    
    return stats


def verify_database(db_path: str = SQLITE_DB_PATH) -> Dict:
    """Verify the database was created correctly."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found at {db_path}")
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Get row count
    cursor.execute("SELECT COUNT(*) FROM transactions")
    row_count = cursor.fetchone()[0]
    
    # Get fraud count
    cursor.execute("SELECT SUM(is_fraud) FROM transactions")
    fraud_count = cursor.fetchone()[0] or 0
    
    # Get column names
    cursor.execute("PRAGMA table_info(transactions)")
    columns = [row[1] for row in cursor.fetchall()]
    
    # Get distinct categories
    cursor.execute("SELECT DISTINCT category FROM transactions LIMIT 20")
    categories = [row[0] for row in cursor.fetchall()]
    
    # Get sample
    cursor.execute("SELECT * FROM transactions LIMIT 3")
    sample = cursor.fetchall()
    
    conn.close()
    
    return {
        'row_count': row_count,
        'fraud_count': fraud_count,
        'columns': columns,
        'categories': categories,
        'sample': sample
    }


def get_schema_info(db_path: str = SQLITE_DB_PATH) -> str:
    """Get database schema information for display."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Get column info
    cursor.execute("PRAGMA table_info(transactions)")
    columns = cursor.fetchall()
    
    # Get stats
    cursor.execute("""
        SELECT 
            COUNT(*) as total,
            SUM(is_fraud) as fraud,
            AVG(amt) as avg_amt,
            MIN(trans_date_trans_time) as min_date,
            MAX(trans_date_trans_time) as max_date
        FROM transactions
    """)
    stats = cursor.fetchone()
    
    conn.close()
    
    info = f"""
        Database Schema
        ===============
        Table: transactions
        Rows: {stats[0]:,}
        Fraud Cases: {stats[1]:,} ({stats[1]/stats[0]*100:.2f}%)
        Avg Amount: ${stats[2]:.2f}
        Date Range: {stats[3]} to {stats[4]}

        Columns:
        """
    for col in columns:
        info += f"  - {col[1]} ({col[2]})\n"
    
    return info


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Load fraud CSV into SQLite")
    parser.add_argument("--sample", type=int, help="Load only N rows for testing")
    parser.add_argument("--verify", action="store_true", help="Verify existing database")
    args = parser.parse_args()
    
    if args.verify:
        print("Verifying database...")
        info = verify_database()
        print(f"Rows: {info['row_count']:,}")
        print(f"Fraud cases: {info['fraud_count']:,}")
        print(f"Columns: {info['columns']}")
        print(f"Categories: {info['categories'][:5]}...")
    else:
        stats = load_csv_to_sqlite(sample_size=args.sample)
        
        print("\nVerifying...")
        info = verify_database()
        print(f"Verified: {info['row_count']:,} rows in database")