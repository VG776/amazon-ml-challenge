"""
Blocking & Candidate Generation Stage.
Generates candidate pairs from S1 to S2 and S3 using multi-key indexing:
- Exact normalized name
- Name token blocking
- Address token / locality blocking
- Phonetic / character n-gram blocking
Measures Candidate Recall: true matches surviving blocking / all true matches.
"""
