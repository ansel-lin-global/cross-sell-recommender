-- Item-item similarity from implicit on-site events, trained on the window that
-- ends the day before $train_end.
--
-- 1. Cap each event type per user, item and day (purchase 3, everything else 1),
--    so one person refreshing a page all day cannot outweigh many people.
-- 2. Weight event types by intent: view 1, add_to_cart 4, begin_checkout 6, purchase 10.
-- 3. Keep each user's $max_items_per_user strongest items.
-- 4. Drop items with fewer than $min_item_users users and pairs with fewer than
--    $min_co_users shared users: thin support gives confident-looking noise.
-- 5. Cosine similarity, then divide by (1 + ln(1 + popularity))^$alpha so the most
--    popular items stop being everyone's nearest neighbour.
-- 6. Keep the top $top_n neighbours per seed item.
WITH daily AS (
    SELECT user_id, item_id, event_date, event_type, count(*) AS raw_n
    FROM events
    WHERE event_date >= CAST($train_end AS DATE) - to_days(CAST($window_days AS INTEGER))
      AND event_date < CAST($train_end AS DATE)
    GROUP BY user_id, item_id, event_date, event_type
),
capped AS (
    SELECT user_id, item_id, event_type,
           CASE WHEN $daily_caps
                THEN least(raw_n, CASE event_type WHEN 'purchase' THEN 3 ELSE 1 END)
                ELSE raw_n
           END AS n
    FROM daily
),
weighted AS (
    SELECT user_id, item_id,
           sum(n * CASE event_type
                       WHEN 'view' THEN 1
                       WHEN 'add_to_cart' THEN 4
                       WHEN 'begin_checkout' THEN 6
                       WHEN 'purchase' THEN 10
                   END) AS w
    FROM capped
    GROUP BY user_id, item_id
),
strongest AS (
    SELECT *
    FROM weighted
    QUALIFY row_number() OVER (PARTITION BY user_id ORDER BY w DESC, item_id)
            <= $max_items_per_user
),
item_stats AS (
    SELECT item_id, count(*) AS n_users, sqrt(sum(w * w)) AS norm
    FROM strongest
    GROUP BY item_id
    HAVING count(*) >= $min_item_users
),
kept AS (
    SELECT s.* FROM strongest s JOIN item_stats USING (item_id)
),
pairs AS (
    SELECT a.item_id AS seed_item, b.item_id AS rec_item,
           sum(a.w * b.w) AS dot, count(*) AS co_users
    FROM kept a
    JOIN kept b ON a.user_id = b.user_id AND a.item_id <> b.item_id
    GROUP BY ALL
    HAVING count(*) >= $min_co_users
),
neighbours AS (
    SELECT p.seed_item, p.rec_item, p.co_users,
           p.dot / (sa.norm * sb.norm) AS similarity,
           sb.n_users AS rec_popularity
    FROM pairs p
    JOIN item_stats sa ON sa.item_id = p.seed_item
    JOIN item_stats sb ON sb.item_id = p.rec_item
)
SELECT seed_item, rec_item, co_users, similarity, rec_popularity,
       similarity / pow(1 + ln(1 + rec_popularity), $alpha) AS score,
       row_number() OVER (PARTITION BY seed_item ORDER BY score DESC, rec_item) AS rank
FROM neighbours
QUALIFY rank <= $top_n
ORDER BY seed_item, rank
