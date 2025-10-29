# Knowledge Graph Extraction with Personality Trait Modeling

This project provides a comprehensive Python solution for extracting knowledge graphs from text documents with personality trait modeling.

## Pipeline Overview

```
Text Document → spaCy NLP (NER + Dependencies) → Entity Extraction → Relation Extraction → Personality Trait Extraction → NetworkX Graph Construction → 
Visualization (Pyvis/Plotly)
```

## Features

- **Entity Extraction**: Uses spaCy's Named Entity Recognition (NER) to identify entities
- **Relation Extraction**: Leverages dependency parsing to extract relationships between entities
- **Personality Trait Modeling**: Extracts Big Five personality traits from text context
- **Graph Construction**: Builds NetworkX graphs with entities and relationships
- **Visualization**: Creates interactive (Pyvis) and static (Plotly) visualizations
- **Export Capabilities**: Exports graphs to JSON format for further analysis

## Dataset

This project uses **synthetic datasets** generated to simulate different difficulty levels for entity–relation–personality extraction.

| Dataset | Description | Example Files |
|----------|--------------|----------------|
| **synthetic_easy** | Simple, short text with clear entities and direct relationships | `synthetic_easy.txt`, `synthetic_easy_gold.json` |
| **synthetic_medium** | Longer sentences and moderately complex relations | `synthetic_medium.txt`, `synthetic_medium_gold.json` |
| **synthetic_hard** | Complex sentence structures and ambiguous references | `synthetic_hard.txt`, `synthetic_hard_gold.json` |

Each dataset contains:
- A **text file** (`.txt`) — the input document for graph extraction  
- A **gold graph file** (`.json`) — the ground truth for evaluation  

These datasets are algorithmically generated to validate the pipeline’s functionality in a controlled and reproducible manner.


You can also replace the text inside `document.txt` with any of the sample texts provided in `sample_texts.py` to quickly test the system.

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. Download spaCy English model:
```bash
python -m spacy download en_core_web_sm
```

## Usage

### Using the synthetic dataset
```bash
# Generate prediction for the easy synthetic document
python example_usage.py /Users/panglang/Downloads/Challenge/synthetic/synthetic_easy.txt \
 /Users/panglang/Downloads/Challenge/output

# Evaluate strictly (no relaxed metrics) against its gold
python evaluation.py \
  --gold /Users/panglang/Downloads/Challenge/synthetic/synthetic_easy_gold.json \
  --pred /Users/panglang/Downloads/Challenge/output/synthetic_easy_graph.json \
  --strict --no_relaxed
```

Repeat similarly for `synthetic_medium` and `synthetic_hard` pairs.


### Command Line Usage

```bash
# Process a text file (export graph + visuals)
python example_usage.py document.txt

# Run demo with sample text
python example_usage.py --demo

# Evaluate against a gold graph JSON
python example_usage.py document.txt results/ --gold gold_graph.json
```

## Personality Trait Extraction

The system extracts Big Five personality traits:
- **Openness**: Creativity, imagination, curiosity
- **Conscientiousness**: Organization, discipline, responsibility
- **Extraversion**: Sociability, assertiveness, energy
- **Agreeableness**: Kindness, cooperation, trust
- **Neuroticism**: Anxiety, emotional instability, stress

## Output Files

- **HTML (Pyvis)**: Interactive graph visualization
- **HTML (Plotly)**: Static graph visualization
- **JSON**: Structured graph data and evaluation metrics for analysis

## Evaluation
Supported metrics:
- **Entities**: precision/recall/F1 (exact id+type and relaxed id-only)
- **Relations**: precision/recall/F1 (exact head-predicate-tail and relaxed head-tail)
- **Personality**: MAE, RMSE, Pearson r (if gold gives numeric 0–1); bucket accuracy (high/medium/low)


## Example

The system can process text like:
```
"John Smith is a creative and innovative software engineer who works at TechCorp. 
He is known for being outgoing and sociable, often organizing team events."
```

And extract:
- Entities: John Smith (PERSON), TechCorp (ORG)
- Relations: John Smith works_at TechCorp
- Personality Traits: John Smith shows high openness and extraversion

## Dependencies

- spaCy: NLP processing and entity recognition
- NetworkX: Graph construction and analysis
- Pyvis: Interactive graph visualization
- Plotly: Static graph visualization
- TextBlob: Sentiment analysis
- NLTK: Text processing utilities
- scikit-learn: Machine learning utilities

## License

This project is open source and available under the MIT License.
