"""Runnable, sensor-free AgriSuggest reconstruction based on supplied excerpts."""
from __future__ import annotations
import csv, io, json, math, os, random, sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
DB = ROOT / "agrisuggest.db"
FEATURES = ("N", "P", "K", "temperature", "humidity", "ph", "rainfall")
# Means and standard deviations follow the supplied paper's 22-crop profiles.
PROFILES = {
"apple":([20.8,134.2,199.9,22.6,92.3,5.93,112.7],[11.8,8.1,3.3,.8,1.5,.27,7.1]),
"banana":([100.2,82,50.1,27.4,80.4,5.98,104.6],[11.1,7.7,3.4,1.4,2.8,.27,9.4]),
"blackgram":([40,67.5,19.2,30,65.1,7.13,67.9],[12.6,7.1,3.2,2.7,2.8,.37,4.2]),
"chickpea":([40.1,67.8,79.9,18.9,16.9,7.34,80.1],[12.1,7.5,3.3,1.2,1.7,.8,7.9]),
"coconut":([22,16.9,30.6,27.4,94.8,5.98,175.7],[11.7,8.4,3,1.4,2.7,.29,29.5]),
"coffee":([101.2,28.7,29.9,25.5,58.9,6.79,158.1],[12.3,7.3,3.2,1.5,5.8,.42,25.7]),
"cotton":([117.8,46.2,19.6,24,79.8,6.91,80.4],[11.6,7.3,3.2,1.1,3.1,.63,11.2]),
"grapes":([23.2,132.5,200.1,23.8,81.9,6.03,69.6],[12.5,7.6,3.3,9.7,1.2,.3,3]),
"jute":([78.4,46.9,40,25,79.6,6.73,174.8],[10.9,7.2,3.3,1.2,5.5,.45,15.1]),
"kidneybeans":([20.8,67.5,20.1,20.1,21.7,5.75,105.9],[10.8,7.6,3.1,2.6,2.2,.14,26.1]),
"lentil":([18.8,68.4,19.4,24.5,64.8,6.93,45.7],[12.2,7.3,2.9,3.3,2.9,.55,5.6]),
"maize":([77.8,48.4,19.8,22.4,65.1,6.25,84.8],[12,8,2.9,2.7,5.4,.41,15.5]),
"mango":([20.1,27.2,29.9,31.2,50.2,5.77,94.7],[12.3,7.7,3.1,2.7,2.8,.7,3.3]),
"mothbeans":([21.4,48,20.2,28.2,53.2,6.83,51.2],[11.3,7.5,3,2.2,6.9,1.86,13.8]),
"mungbean":([21,47.3,19.9,28.5,85.5,6.72,48.4],[11.5,7.9,3.1,.8,2.8,.29,7.1]),
"muskmelon":([100.3,17.7,50.1,28.7,92.3,6.36,24.7],[12.2,7.2,3.2,.9,1.5,.23,2.8]),
"orange":([19.6,16.5,10,22.8,92.2,7.02,110.5],[11.9,7.7,3.1,7.3,1.4,.58,5.7]),
"papaya":([49.9,59.1,50,33.7,92.4,6.74,142.6],[12.2,7.1,3.1,6.3,1.4,.15,64.4]),
"pigeonpeas":([20.7,67.7,20.3,27.7,48.1,5.79,149.5],[11.8,7.3,2.8,5.7,11,.83,33]),
"pomegranate":([18.9,18.8,40.2,21.8,90.1,6.43,107.5],[12.6,7.4,3,2.2,2.8,.49,2.9]),
"rice":([79.9,47.6,39.9,23.7,82.3,6.43,236.2],[11.9,7.9,2.9,2,1.4,.77,34.3]),
"watermelon":([99.4,17,50.2,25.6,85.2,6.5,50.8],[12.6,7.5,3.3,.9,3,.28,5.9]),
}
PRESETS = [
{"id":"indo_gangetic","name":"Indo-Gangetic Alluvial","expected_crop":"rice","inputs":{"N":82,"P":48,"K":40,"temperature":23.5,"humidity":82.49,"ph":6.4,"rainfall":210}},
{"id":"deccan_black","name":"Deccan Black Cotton Soil","expected_crop":"cotton","inputs":{"N":118,"P":46,"K":20,"temperature":24,"humidity":76.61,"ph":7,"rainfall":80}},
{"id":"arid_sandy","name":"Arid / Semi-Arid Sandy","expected_crop":"mothbeans","inputs":{"N":22,"P":48,"K":20,"temperature":28.5,"humidity":48.01,"ph":6.9,"rainfall":45}},
{"id":"coastal_humid","name":"Coastal Humid Belt","expected_crop":"coconut","inputs":{"N":22,"P":17,"K":30,"temperature":27.5,"humidity":95.1,"ph":6,"rainfall":180}},
{"id":"temperate_highland","name":"Temperate Highland","expected_crop":"apple","inputs":{"N":20,"P":135,"K":200,"temperature":22,"humidity":91.98,"ph":5.9,"rainfall":112}},
{"id":"subtropical_hill","name":"Subtropical Hill Plantation","expected_crop":"coffee","inputs":{"N":102,"P":29,"K":30,"temperature":25.5,"humidity":67.61,"ph":6.8,"rainfall":160}},
]
TITLES={"blackgram":"Blackgram (Urad)","chickpea":"Chickpea (Chana)","kidneybeans":"Kidneybeans (Rajma)","mothbeans":"Mothbeans (Matki)","mungbean":"Mungbean (Moong)","pigeonpeas":"Pigeonpeas (Tur/Arhar)","rice":"Rice (Paddy)","maize":"Maize (Corn)"}
LIMITS={"N":(0,200),"P":(0,200),"K":(0,250),"temperature":(-5,60),"humidity":(5,100),"ph":(3,10),"rainfall":(0,450)}
app=FastAPI(title="AgriSuggest API",version="1.0.0",description="Reconstructed sensor-free crop recommendation demo")
app.mount("/static",StaticFiles(directory=ROOT/"frontend"),name="static")

def connect():
    c=sqlite3.connect(DB); c.row_factory=sqlite3.Row
    c.execute("CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, created_at TEXT, crop TEXT, confidence REAL, inputs TEXT)")
    return c

class PredictionInput(BaseModel):
    N: float=Field(ge=0,le=200); P: float=Field(ge=0,le=200); K: float=Field(ge=0,le=250)
    temperature: float=Field(ge=-5,le=60); humidity: float=Field(ge=5,le=100); ph: float=Field(ge=3,le=10); rainfall: float=Field(ge=0,le=450)
    save_log: bool=False

def score(data):
    x=[float(data[f]) for f in FEATURES]; vals=[]
    for name,(mu,sd) in PROFILES.items():
        d=sum(((v-m)/max(s,.25))**2 for v,m,s in zip(x,mu,sd))/len(x)
        vals.append((name,d))
    vals.sort(key=lambda t:t[1]); raw=[math.exp(-min(d,80)/2) for _,d in vals]; total=sum(raw) or 1
    ranked=[(name,p/total) for (name,_),p in zip(vals,raw)]
    return ranked

def analyze(data):
    ranked=score(data); crop,p=ranked[0]
    t=float(data["temperature"]); rh=float(data["humidity"])
    es=.61078*math.exp(17.27*t/(t+237.3)); vpd=max(0,es*(1-rh/100))
    entropy=-sum(q*math.log2(max(q,1e-12)) for _,q in ranked)
    n,pv,k=(float(data[z]) for z in ("N","P","K")); total=n+pv+k
    props=[v/total*100 if total else 0 for v in (n,pv,k)]
    shi=max(0,min(100,.30*max(0,100-abs(float(data['ph'])-6.5)*32)+.25*max(15,min(100,n/80*100))+.25*max(15,min(100,pv/40*100))+.20*max(15,min(100,k/40*100))))
    features=[]
    mu,sd=PROFILES[crop]
    for i,f in enumerate(FEATURES):
        z=(float(data[f])-mu[i])/max(sd[i],.25)
        features.append({"feature":f,"input":round(float(data[f]),2),"ideal_mean":mu[i],"similarity_pct":round(max(5,min(99,100*math.exp(-.22*z*z))),1),"status":"Within Ideal Range" if abs(z)<=1.25 else "Outside Ideal Range"})
    return {"top_crop":{"crop":crop,"title":TITLES.get(crop,crop.title()),"ensemble_pct":round(p*100,2)},"top_5":[{"crop":c,"title":TITLES.get(c,c.title()),"ensemble_pct":round(q*100,2)} for c,q in ranked[:5]],"vpd":{"es_kpa":round(es,3),"vpd_kpa":round(vpd,3),"zone":"Low (humidity/fog risk)" if vpd<.4 else "Optimal photosynthesis" if vpd<=1.25 else "Moderate evaporative demand" if vpd<=1.6 else "High (arid stress)"},"entropy":{"bits":round(entropy,3),"certainty_pct":round(max(0,100*(1-entropy/math.log2(len(ranked)))),1)},"soil":{"shi":round(shi,1),"npk_ratio":" : ".join(f"{v/max(min(x for x in (n,pv,k) if x>0),1):.1f}" for v in (n,pv,k)),"proportions":props},"explainability":{"overall_similarity_pct":round(sum(x['similarity_pct'] for x in features)/len(features),1),"features":features}}

@app.get("/",response_class=HTMLResponse)
def home(): return (ROOT/"frontend"/"index.html").read_text(encoding="utf-8")
@app.get("/api/health")
def health(): return {"status":"ok","app":"AgriSuggest","engine_mode":"centroid_reconstruction","crops_loaded":len(PROFILES)}
@app.get("/api/predict/presets")
def presets(): return {"presets":PRESETS,"features":{f:{"label":f,"min":LIMITS[f][0],"max":LIMITS[f][1]} for f in FEATURES}}
@app.post("/api/predict")
def predict(payload:PredictionInput):
    data=payload.model_dump(); save=data.pop("save_log"); result=analyze(data)
    if save:
        with connect() as c:
            cur=c.execute("INSERT INTO history(created_at,crop,confidence,inputs) VALUES(?,?,?,?)",(datetime.now(timezone.utc).isoformat(),result['top_crop']['crop'],result['top_crop']['ensemble_pct'],json.dumps(data))); result['log_id']=cur.lastrowid
    return result
@app.get("/api/crops")
def crops(q:Optional[str]=None):
    names=[{"crop":c,"title":TITLES.get(c,c.title()),"mean":{f:PROFILES[c][0][i] for i,f in enumerate(FEATURES)}} for c in PROFILES]
    if q: names=[x for x in names if q.lower() in x['crop'].lower() or q.lower() in x['title'].lower()]
    return {"count":len(names),"total":len(PROFILES),"crops":names}
@app.get("/api/history")
def history(limit:int=Query(100,ge=1,le=500)):
    with connect() as c: rows=c.execute("SELECT * FROM history ORDER BY id DESC LIMIT ?",(limit,)).fetchall()
    return {"count":len(rows),"items":[dict(r) for r in rows]}
@app.get("/api/history/export")
def export():
    with connect() as c: rows=c.execute("SELECT * FROM history ORDER BY id DESC").fetchall()
    out=io.StringIO(); w=csv.writer(out); w.writerow(["id","created_at","crop","confidence","inputs"])
    w.writerows([tuple(r) for r in rows]); return Response(out.getvalue(),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=agrisuggest_history.csv"})
@app.post("/api/predict/simulate-climate")
def simulate(payload:PredictionInput,delta_temp:float=2.5,delta_rain_pct:float=-20,iterations:int=60):
    data=payload.model_dump(); data.pop("save_log",None); rng=random.Random(42); counts={}
    for _ in range(max(20,min(iterations,200))):
        sample=dict(data); sample['temperature']=max(-5,min(60,data['temperature']+delta_temp+rng.gauss(0,.4))); sample['rainfall']=max(0,data['rainfall']*(1+delta_rain_pct/100)+rng.gauss(0,max(5,data['rainfall']*.05)))
        c=analyze(sample)['top_crop']['crop']; counts[c]=counts.get(c,0)+1
    base=analyze(data)['top_crop']['crop']; total=sum(counts.values())
    return {"baseline":base,"distribution":[{"crop":c,"runs":n,"pct":round(n/total*100,1)} for c,n in sorted(counts.items(),key=lambda z:-z[1])],"retention_rate_pct":round(counts.get(base,0)/total*100,1),"iterations":total}

if __name__=="__main__":
    import uvicorn
    uvicorn.run("agrisuggest_app:app",host=os.getenv("HOST","127.0.0.1"),port=int(os.getenv("PORT","8000")),reload=False)
