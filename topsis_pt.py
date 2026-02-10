import time
from turtle import st
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import evaluate

medical_text="""Hypertension is a chronic medical condition in which the blood pressure in the arteries is persistently elevated.
Long-term high blood pressure is a major risk factor for coronary artery disease, stroke, heart failure, and kidney disease.
Lifestyle changes and medications can lower blood pressure and reduce the risk of health complications."""
reference_summary="""Hypertension is a long-term condition characterized by elevated blood pressure that increases the risk of cardiovascular
and kidney diseases. Lifestyle modifications and medications help reduce these risks."""

models={
    "BioBART": "GanjinZero/biobart-v2-base",
    "PEGASUS-PubMed": "google/pegasus-pubmed",
    "BART-CNN": "facebook/bart-large-cnn",
    "T5": "t5-base"
}
rouge=evaluate.load("rouge")
result=[]

for model_name, model_path in models.items():
    tokenizer=AutoTokenizer.from_pretrained(model_path)
    model=AutoModelForSeq2SeqLM.from_pretrained(model_path)
    
    inputs=tokenizer(medical_text, return_tensors="pt", max_length=512, truncation=True)
    
    st=time.time()
    outputs=model.generate(**inputs, max_length=100, min_length=30, do_sample=False)
    et=time.time()

    summary=tokenizer.decode(outputs[0], skip_special_tokens=True)
    rouge_score=rouge.compute(predictions=[summary], references=[reference_summary])
    result.append({
        "Model": model_name,
        "ROUGE-1": rouge_score['rouge1'],
        "ROUGE-2": rouge_score['rouge2'],
        "ROUGE-L": rouge_score['rougeL'],
        "Time (s)": et-st
    })

df=pd.DataFrame(result)
print(df)

df.to_csv("models.csv", index=False)
#topsis
import sys
import pandas as pd
import numpy as np


def error(msg):
    print("Error",msg)
    sys.exit(1)

if len(sys.argv) != 5:
    error("Correct usage: python topsis.py input.csv weights impacts output.csv")

input_file=sys.argv[1]
weights=sys.argv[2]
impacts=sys.argv[3]
output_file=sys.argv[4]

try:
    data=pd.read_csv(input_file)
except FileNotFoundError:
    error("Input file not found")

if data.shape[1]<3:
    error("Input file must contain at least 3 columns")

decision=data.iloc[:,1:]

try:
    decision=decision.astype(float)
except:
    error("From 2nd column to last must contain numeric values only")

if "," not in weights or "," not in impacts:
    error("Weights and impacts must be comma separated")

try:
    wgt=list(map(float, weights.split(",")))
except:
    error("Weights must be numeric")

imp=impacts.split(",")
count=decision.shape[1]

if len(wgt)!=count:
    error("Number of weights must match number of criteria columns")
if len(imp)!=count:
    error("Number of impacts must match number of criteria columns")
if not all(i in ['+', '-'] for i in imp):
    error("Impacts must be + or - only")


#  TOPSIS CALCULATION
norm=decision/np.sqrt((decision**2).sum())
weighted=norm*wgt

best=[]
worst=[]

for i in range(count):
    if imp[i]=='+':
        best.append(weighted.iloc[:, i].max())
        worst.append(weighted.iloc[:, i].min())
    else:
        best.append(weighted.iloc[:, i].min())
        worst.append(weighted.iloc[:, i].max())

best=np.array(best)
worst=np.array(worst)

d_best=np.sqrt(((weighted-best) ** 2).sum(axis=1))
d_worst=np.sqrt(((weighted-worst) ** 2).sum(axis=1))

score=d_worst/(d_best + d_worst)

data["Topsis Score"]=score
data["Rank"]=score.rank(ascending=False)

data.to_csv(output_file, index=False)

print("Success ", output_file)







