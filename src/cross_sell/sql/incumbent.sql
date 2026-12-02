-- Incumbent recommender stand-in: what each cohort row would get from the system
-- that was live before the switch.
--   * Users with at least 5 distinct items viewed in the last 30 days get a personal
--     list: their 5 most-viewed items.
--   * Everyone else gets the same day's popularity list: top 5 items by views over
--     the previous 7 days.
WITH recent AS (
    SELECT c.row_id, e.item_id, count(*) AS n
    FROM cohort c
    JOIN events e
      ON e.user_id = c.user_id
     AND e.event_type = 'view'
     AND e.event_date >= c.list_date - INTERVAL 30 DAY
     AND e.event_date < c.list_date
    GROUP BY ALL
),
personal AS (
    SELECT row_id
    FROM recent
    GROUP BY row_id
    HAVING count(*) >= 5
),
model AS (
    SELECT row_id, item_id,
           row_number() OVER (PARTITION BY row_id ORDER BY n DESC, item_id) AS slot
    FROM recent
    WHERE row_id IN (SELECT row_id FROM personal)
    QUALIFY slot <= 5
),
days AS (SELECT DISTINCT list_date FROM cohort),
views AS (
    SELECT d.list_date, e.item_id, count(*) AS n
    FROM days d
    JOIN events e
      ON e.event_type = 'view'
     AND e.event_date >= d.list_date - INTERVAL 7 DAY
     AND e.event_date < d.list_date
    GROUP BY ALL
),
popular AS (
    SELECT list_date, item_id,
           row_number() OVER (PARTITION BY list_date ORDER BY n DESC, item_id) AS slot
    FROM views
    QUALIFY slot <= 5
)
SELECT row_id, slot, item_id, 'model' AS source FROM model
UNION ALL
SELECT c.row_id, p.slot, p.item_id, 'popular' AS source
FROM cohort c
JOIN popular p USING (list_date)
WHERE c.row_id NOT IN (SELECT row_id FROM personal)
ORDER BY row_id, slot
