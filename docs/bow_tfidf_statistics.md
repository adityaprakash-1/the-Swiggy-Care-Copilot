# Bag-of-Words and Manual TF-IDF Statistics

## Dataset statistics
- Documents: 900
- Vocabulary size: 394
- Total token occurrences: 12092
- Average document length: 13.44 tokens

## Top 15 Bag-of-Words terms

| Term | Total frequency |
|---|---:|
| the | 853 |
| my | 388 |
| is | 371 |
| was | 360 |
| and | 360 |
| order | 350 |
| not | 289 |
| a | 223 |
| i | 213 |
| also | 192 |
| in | 151 |
| but | 146 |
| refund | 129 |
| has | 126 |
| it | 125 |

## Manual TF-IDF calculation

Term frequency (TF) is the number of occurrences of a term in a document.

The smoothed inverse document frequency is:

IDF = log((N + 1) / (DF + 1)) + 1

TF-IDF = TF * IDF

The resulting document vector is L2-normalized.

### Example: first document

| Term | TF | Document frequency | IDF | Normalized TF-IDF |
|---|---:|---:|---:|---:|
| i | 1 | 209 | 2.4564 | 0.1933 |
| was | 1 | 302 | 2.0898 | 0.1645 |
| promised | 1 | 54 | 3.7962 | 0.2988 |
| a | 1 | 211 | 2.4469 | 0.1926 |
| refund | 1 | 129 | 2.9360 | 0.2311 |
| but | 1 | 143 | 2.8337 | 0.2230 |
| nothing | 1 | 25 | 4.5454 | 0.3577 |
| has | 1 | 126 | 2.9593 | 0.2329 |
| come | 1 | 25 | 4.5454 | 0.3577 |
| back | 1 | 47 | 3.9323 | 0.3095 |

## Implementation notes

- Bag-of-Words counts were calculated using Python token counters.
- Document frequency counts the number of documents containing each term.
- IDF and TF-IDF values were calculated manually using the formulas above.
- These statistics describe the ticket corpus; model evaluation uses a separate stratified train/test split.
