-- Votes on 「萌えゲー」 (pov id 33) per EGS game.
SELECT game, SUM(count) AS egs_moe
FROM povgroups_toukei
WHERE pov = 33
GROUP BY game
