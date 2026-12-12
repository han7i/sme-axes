-- Total POV votes per EGS game (all 215 POVs, all A/B/C tiers).
SELECT game, SUM(count) AS egs_pov
FROM povgroups_toukei
GROUP BY game
