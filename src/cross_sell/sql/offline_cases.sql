-- Offline evaluation cases for one anchor date.
--   Population: online users with a seed before the anchor (a purchase in the last
--   90 days or a view in the last 30).
--   Primary seed line: line of the latest purchase, else of the latest view.
--   Ground truth: items purchased in the $horizon_days from the anchor whose line
--   differs from the primary seed line. Buying another unit of the same line is not
--   a cross-sell and does not count.
WITH anchor AS (SELECT CAST($anchor AS DATE) AS d),
seed_events AS (
    SELECT e.user_id, e.item_id, e.event_date, e.event_type
    FROM events e, anchor a
    WHERE e.event_date < a.d
      AND (
          (e.event_type = 'purchase' AND e.event_date >= a.d - INTERVAL 90 DAY)
          OR (e.event_type = 'view' AND e.event_date >= a.d - INTERVAL 30 DAY)
      )
),
primary_seed AS (
    SELECT s.user_id, i.line AS seed_line
    FROM seed_events s
    JOIN items i USING (item_id)
    QUALIFY row_number() OVER (
        PARTITION BY s.user_id
        ORDER BY s.event_type = 'purchase' DESC, s.event_date DESC, s.item_id DESC
    ) = 1
),
truth AS (
    SELECT DISTINCT e.user_id, e.item_id
    FROM events e, anchor a
    WHERE e.event_type = 'purchase'
      AND e.event_date >= a.d
      AND e.event_date < a.d + to_days(CAST($horizon_days AS INTEGER))
)
SELECT p.user_id, p.seed_line, t.item_id AS truth_item
FROM primary_seed p
LEFT JOIN truth t
  ON t.user_id = p.user_id
 AND (SELECT line FROM items WHERE item_id = t.item_id) <> p.seed_line
ORDER BY p.user_id, truth_item
