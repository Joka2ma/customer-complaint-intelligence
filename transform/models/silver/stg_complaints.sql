SELECT
    b.complaint_id,
    b.clean_text,
    b.label AS label_id,
    l.intent_name,
    LENGTH(b.clean_text) as char_length,
    b.ingested_at

FROM {{source ('bronze','complaints_raw')}} b
INNER JOIN {{ref('intent_lookup')}} l
    ON b.label = l.label_id
WHERE LENGTH(b.clean_text)>=15