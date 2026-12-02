-- Cross-category serving: five slots for every row of `targets`.
--
-- Inputs
--   targets(row_id, user_id, list_date, registered_line)   registered_line may be NULL
--   similarity(model_date, seed_item, rec_item, co_users, score, rank)
--   items, events, registrations
--
-- Each row uses the latest similarity model trained on or before its list_date and
-- tries seeds in order; the first tier with any candidate wins:
--   1 latest purchase (90 days)      item seed
--   2 second-latest purchase         item seed
--   3 registered line                line seed
--   4 other most recent registration line seed
--   5 latest view (30 days)          item seed
-- Candidates are restricted to other lines (not the seed's line and not the row's
-- registered line) *before* ranking, from the seed's top $candidate_depth neighbours
-- with at least $min_co_users shared users. Remaining slots are filled from the
-- day's popularity list, also excluding the registered line.
WITH models AS (SELECT DISTINCT model_date FROM similarity),
row_model AS (
    SELECT t.*, max(m.model_date) AS model_date
    FROM targets t
    JOIN models m ON m.model_date <= t.list_date
    GROUP BY ALL
),
usable AS (
    SELECT s.model_date, s.seed_item, si.line AS seed_line, s.rec_item, ri.line AS rec_line,
           s.score
    FROM similarity s
    JOIN items si ON si.item_id = s.seed_item
    JOIN items ri ON ri.item_id = s.rec_item
    WHERE s.co_users >= $min_co_users
      AND s.rank <= $candidate_depth
      AND ri.line <> si.line
),
line_lists AS (
    SELECT model_date, seed_line, rec_item, rec_line, sum(score) AS score
    FROM usable
    GROUP BY ALL
),
purchases AS (
    SELECT r.row_id, e.item_id, max(e.event_date) AS last_date
    FROM row_model r
    JOIN events e
      ON e.user_id = r.user_id
     AND e.event_type = 'purchase'
     AND e.event_date >= r.list_date - INTERVAL 90 DAY
     AND e.event_date < r.list_date
    GROUP BY ALL
),
ranked_purchases AS (
    SELECT row_id, item_id,
           row_number() OVER (PARTITION BY row_id ORDER BY last_date DESC, item_id) AS k
    FROM purchases
    QUALIFY k <= 2
),
latest_view AS (
    SELECT r.row_id, e.item_id
    FROM row_model r
    JOIN events e
      ON e.user_id = r.user_id
     AND e.event_type = 'view'
     AND e.event_date >= r.list_date - INTERVAL 30 DAY
     AND e.event_date < r.list_date
    QUALIFY row_number() OVER (PARTITION BY r.row_id ORDER BY e.event_date DESC, e.item_id) = 1
),
other_registration AS (
    SELECT r.row_id, g.line
    FROM row_model r
    JOIN registrations g
      ON g.user_id = r.user_id
     AND g.reg_date < r.list_date
     AND g.line IS DISTINCT FROM r.registered_line
    QUALIFY row_number() OVER (PARTITION BY r.row_id ORDER BY g.reg_date DESC, g.line) = 1
),
item_seeds AS (
    SELECT row_id, CASE k WHEN 1 THEN 1 ELSE 2 END AS tier, item_id AS seed_item
    FROM ranked_purchases
    UNION ALL
    SELECT row_id, 5, item_id FROM latest_view
),
line_seeds AS (
    SELECT row_id, 3 AS tier, registered_line AS seed_line
    FROM row_model WHERE registered_line IS NOT NULL
    UNION ALL
    SELECT row_id, 4, line FROM other_registration
),
candidates AS (
    SELECT s.row_id, s.tier, u.rec_item, u.score
    FROM item_seeds s
    JOIN row_model r USING (row_id)
    JOIN usable u ON u.model_date = r.model_date AND u.seed_item = s.seed_item
    WHERE u.rec_line IS DISTINCT FROM r.registered_line
    UNION ALL
    SELECT s.row_id, s.tier, l.rec_item, l.score
    FROM line_seeds s
    JOIN row_model r USING (row_id)
    JOIN line_lists l ON l.model_date = r.model_date AND l.seed_line = s.seed_line
    WHERE l.rec_line IS DISTINCT FROM r.registered_line
),
best_tier AS (
    SELECT row_id, min(tier) AS tier FROM candidates GROUP BY row_id
),
chosen AS (
    SELECT c.row_id, c.rec_item AS item_id, c.tier,
           row_number() OVER (PARTITION BY c.row_id ORDER BY max(c.score) DESC, c.rec_item)
               AS slot
    FROM candidates c
    JOIN best_tier b USING (row_id, tier)
    GROUP BY c.row_id, c.rec_item, c.tier
    QUALIFY slot <= 5
),
days AS (SELECT DISTINCT list_date FROM targets),
day_views AS (
    SELECT d.list_date, e.item_id, count(*) AS n
    FROM days d
    JOIN events e
      ON e.event_type = 'view'
     AND e.event_date >= d.list_date - INTERVAL 7 DAY
     AND e.event_date < d.list_date
    GROUP BY ALL
),
fill AS (
    SELECT r.row_id, v.item_id,
           row_number() OVER (PARTITION BY r.row_id ORDER BY v.n DESC, v.item_id)
               + coalesce((SELECT count(*) FROM chosen c WHERE c.row_id = r.row_id), 0) AS slot
    FROM targets r
    JOIN day_views v USING (list_date)
    JOIN items i ON i.item_id = v.item_id
    WHERE i.line IS DISTINCT FROM r.registered_line
      AND NOT EXISTS (
          SELECT 1 FROM chosen c WHERE c.row_id = r.row_id AND c.item_id = v.item_id
      )
    QUALIFY slot <= 5
)
SELECT row_id, slot, item_id,
       CASE tier
           WHEN 1 THEN 'purchase'
           WHEN 2 THEN 'second_purchase'
           WHEN 3 THEN 'registered_line'
           WHEN 4 THEN 'other_registration'
           WHEN 5 THEN 'view'
       END AS source
FROM chosen
UNION ALL
SELECT row_id, slot, item_id, 'popular' AS source FROM fill
ORDER BY row_id, slot
