from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from app.ml import train,predict
app=FastAPI(title='BioMedAI')
class Query(BaseModel):
    question:str=Field(min_length=1,max_length=2000)
    generate:bool=True
class Features(BaseModel):
    values:list[float]
@app.get('/health')
def health(): return {'status':'ok'}
@app.get('/metrics')
def metrics(): return train()[-1]
@app.get('/sample')
def sample():
    d=train()[0]; return {'names':list(d.feature_names),'values':d.data.iloc[0].tolist()}
@app.post('/predict')
def prediction(body:Features):
    try: return {'malignant_class_scores':predict(body.values),'notice':'Educational only; not a diagnosis.'}
    except ValueError as e: raise HTTPException(422,str(e))
@app.post('/documents')
def documents(file:UploadFile=File(...)):
    from app.rag import ingest
    raw=file.file.read(20*1024*1024+1)
    if len(raw)>20*1024*1024 or not raw.startswith(b'%PDF'): raise HTTPException(400,'PDF required, maximum 20 MB')
    try: return {'chunks':ingest(raw,file.filename or 'document.pdf')}
    except Exception as e: raise HTTPException(400,str(e))
@app.post('/ask')
def question(body:Query):
    from app.rag import ask
    return ask(body.question,body.generate)
