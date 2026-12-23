# Policy Retrieval Evaluation

## Dataset

- Policy chunks: 12
- Test queries: 12

## Retrieval Results

| Method | Top K | Correct | Accuracy |
|---|---:|---:|---:|
| unigram | 1 | 12/12 | 100.00% |
| unigram | 3 | 12/12 | 100.00% |
| unigram_bigram | 1 | 12/12 | 100.00% |
| unigram_bigram | 3 | 12/12 | 100.00% |

## Interpretation

Both retrieval configurations correctly retrieved the expected policy for all 12 test queries at Top 1 and Top 3.

These results represent a small, manually constructed test set based on the available policy handbook. They should not be interpreted as a guarantee of performance on unseen customer queries.

The retrieval system uses TF-IDF and cosine similarity. It does not use a pretrained transformer model.
