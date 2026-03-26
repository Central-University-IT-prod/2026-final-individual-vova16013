class PipelineConfig:
    TARGET_WINDOW_FRACTION = 0.20
    TX_DATE_COL = 'event_date'
    ACT_DATE_COL = 'activation_date'
    REC_DATE_COL = 'date_operated'
    SEEN_DATE_COL = 'start_date' # В offer_seens обычно это старт показа
    REW_DATE_COL = 'event_date'