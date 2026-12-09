SELECT 
    complaint_id,
    clean_text AS text_feature,
    intent_name AS target_intent,
    char_length,
    CASE 
        WHEN ABS(MOD(hashtext(complaint_id),10))< 8 THEN 'train'
        ELSE 'test'
    END AS dataset_split

FROM {{ref('stg_complaints')}}