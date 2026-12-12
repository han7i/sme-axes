-- EGS game id -> VNDB id ('v1234'). Rows without a VNDB link are skipped.
SELECT id, vndb
FROM gamelist
WHERE vndb IS NOT NULL AND vndb <> ''
