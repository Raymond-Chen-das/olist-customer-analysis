"""Verify the retrospective 180-day cohort and the timing of repeat orders."""
from pathlib import Path
import sqlite3
from contextlib import closing

path = Path(__file__).resolve().parent / 'data/olist.db'
query = """
WITH ranked AS (
  SELECT customer_unique_id id, order_id, order_purchase_timestamp dt,
         order_delivered_customer_date delivered,
         row_number() OVER(PARTITION BY customer_unique_id
                           ORDER BY order_purchase_timestamp,order_id) AS seq
  FROM delivered_orders
), reviews AS (
  SELECT order_id, max(review_answer_timestamp) AS answered
  FROM order_reviews GROUP BY order_id
), cohort AS (
  SELECT a.id, a.dt, b.dt AS next_dt, a.delivered, r.answered,
         CASE WHEN julianday(b.dt)-julianday(a.dt)<=180 THEN 1 ELSE 0 END AS y
  FROM ranked a LEFT JOIN ranked b ON a.id=b.id AND b.seq=2
  LEFT JOIN reviews r ON r.order_id=a.order_id
  WHERE a.seq=1 AND date(a.dt)<='2018-04-20'
)
SELECT COUNT(*), SUM(y),
       SUM(y=1 AND next_dt<delivered),
       SUM(y=1 AND next_dt<answered),
       SUM(y=1 AND (next_dt<delivered OR next_dt<answered)),
       SUM(y=1 AND next_dt=dt),
       SUM(m.customer_unique_id IS NULL OR y IS NOT m.repurchase_180d)
FROM cohort c LEFT JOIN model_features m ON m.customer_unique_id=c.id
"""
with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
    result=db.execute(query).fetchone()
    assert result == (66717,1976,920,998,1001,208,0), result
    print('n, positives, before delivery, before final review, union, ties, label mismatch:',result)
