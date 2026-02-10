# Medical Text Summarization using Pre-trained Models and TOPSIS

### Overview
This project performs text summarization in the medical domain using multiple pre-trained transformer models from the Hugging Face library. The models are compared and ranked using the TOPSIS method.

### Domain
- Medical / Healthcare  
- Task:Text Summarization

### Models Used
- BioBART 
- PEGASUS-PubMed
- BART-CNN 
- T5 

### Methodology
- A medical paragraph is given as input to each model.
- Each model generates a summary.
- Performance is evaluated using ROUGE metrics and execution time.
- The results are stored in a CSV file.

### Evaluation Metrics
- ROUGE-1
- ROUGE-2
- ROUGE-L
- Time taken for summarization

### TOPSIS
TOPSIS is applied to rank the models based on ROUGE scores (benefit criteria) and execution time (cost criterion).

### Results
- A result table containing evaluation metrics and TOPSIS scores is generated in output.csv file

### How to Run
```bash
python topsis_pt.py models.csv "0.3,0.3,0.3,0.3" "+,+,+,-"  output.csv
---
