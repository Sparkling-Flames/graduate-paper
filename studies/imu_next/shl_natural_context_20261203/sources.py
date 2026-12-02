"""Prepare source-traceable representations without exporting network names or locations."""
from zipfile import ZipFile

import numpy as np
import pandas as pd


def observed(lines):
    parts=[]
    for line in lines:
        if not line.strip(b"\x00\r\n"):
            continue
        fields=line.decode().rstrip("\r\n").split(";")
        assert (len(fields)-4)%5==0
        for j in range(4,len(fields),5):
            mac,ssid,rssi,freq,cap=fields[j:j+5]
            parts.append((int(fields[0]),mac[:8],int(rssi),bool(ssid and mac and cap)))
    if not parts:
        return pd.Series(dtype=str,index=pd.Index([],dtype=int)),np.array([],dtype=int)
    ap=pd.DataFrame(parts,columns=["ms","prefix","rssi","complete"])
    ap["second"]=ap.ms.round(-3).astype("int64")//1000
    # Match the published high-RSSI prefix branch's order of filtering and deduplication.
    all_epochs=ap.loc[ap.complete & ap.rssi.between(-100,0),"second"].unique()
    ap=ap.sort_values(["second","rssi"],ascending=[True,False]).drop_duplicates(["second","prefix"])
    high=ap.loc[ap.complete & ap.rssi.between(-70,0)]
    signatures=high.groupby("second",sort=False).head(5).groupby("second").prefix.agg("|".join)
    return signatures,all_epochs


def align(labels, lines):
    signatures,all_epochs=observed(lines)
    raw=pd.Series(signatures.index,index=signatures.index)
    def filled(index):
        return raw.reindex(index).ffill(limit=30).bfill(limit=30).reindex(labels.index)
    historical=np.r_[labels.index,np.setdiff1d(all_epochs,labels.index)]
    union=filled(np.union1d(labels.index,all_epochs))
    labels=labels.copy()
    labels["donor"]=union.where(union.eq(filled(historical)))
    sec=labels.index.to_numpy()
    labels["donor"]=labels.donor.where((abs(sec-labels.donor)<=30)&(sec//86400==labels.donor//86400))
    labels["wifi"]=labels.donor.map(signatures)
    labels["pure_source"]=labels.groupby("donor").label.transform("nunique").eq(1)
    return labels


def stats(v):
    return np.concatenate([v.mean(0),v.std(0),v.min(0),*np.quantile(v,[.25,.5,.75],axis=0),v.max(0)])


def chunks(keys):
    cuts=np.r_[0,np.flatnonzero(np.diff(keys))+1,len(keys)]
    return zip(cuts[:-1],cuts[1:])


def frame(table, keys, features):
    table=table.reindex(keys)
    table=table.assign(second=keys)
    good=table.donor.notna() & table.label.between(1,8) & table.pure_source.eq(True)
    return table[good].reset_index(drop=True),np.stack(features)[good]


def preview(cache):
    frames=[];arrays=[];coverage=[]
    for path in sorted((cache/"hips").glob("U?_*.npz")):
        with np.load(path) as f: t,v,ty,y=(f[k] for k in ("t","acc","ty","y"))
        ly=pd.DataFrame({"second":(ty+500)//1000,"label":y}).groupby("second").label.agg(["min","max"])
        labels=ly[["min"]].rename(columns={"min":"label"});labels.loc[ly["min"]!=ly["max"],"label"]=0
        with path.with_name(path.stem+"_wifi.txt").open("rb") as wifi:table=align(labels,wifi)
        keys=[];fvec=[]
        secs=(t+500)//1000
        assert np.all(np.diff(t)>0)
        for a,b in chunks(secs):
            x=v[a:b].astype(float)
            if b-a<95 or t[b-1]-t[a]<940 or np.diff(t[a:b]).max()>30 or not np.isfinite(x).all():continue
            rms=np.sqrt(np.mean(x*x))
            if rms==0:continue
            vec=stats(np.c_[x,np.linalg.norm(x,axis=1)])
            keys.append(secs[a]);fvec.append([vec,vec/9.80665,vec/rms])
        m,x=frame(table,keys,fvec)
        m["session"]=path.stem
        coverage.append((path.stem,len(table),int(table.donor.notna().sum()),len(m)))
        frames.append(m);arrays.append(x)
    assert len(frames)==9
    return pd.concat(frames,ignore_index=True),np.concatenate(arrays),coverage


def challenge(cache):
    with ZipFile(cache/"val.zip") as z:
        y=pd.read_csv(z.open("Label.txt"),header=None,sep=r"\s+",names=["ms","label"])
        y.index=y.ms.round(-3).astype("int64")//1000
        assert y.index.is_unique
        with z.open("WiFi.txt") as f:tab=align(y.sort_index(),f)
        times=[];keys=[];features=[]
        with z.open("GPS.txt") as f:
            for line in f:
                row=np.fromstring(line,sep=" ")
                sec=int(np.rint(row[0]/1000));times.append(sec)
                # Three header fields, four values per satellite, then the satellite count.
                satellites=row[3:-1].reshape(-1,4)
                assert len(satellites)==row[-1]
                snr=satellites[:,1]
                if len(snr)<2 or not np.isfinite(snr).all() or (snr<0).any():continue
                power=10**(snr/10)
                vectors=[np.r_[stats(a[:,None]),len(a)] for a in (snr,power,power/np.sqrt(np.mean(power**2)))]
                keys.append(sec);features.append(vectors)
    unique=pd.Series(times).value_counts()
    take=unique.loc[keys].to_numpy()==1
    m,x=frame(tab,np.asarray(keys)[take],np.asarray(features)[take])
    m["session"]=(m.second//86400).astype(str)
    return m,x,[("validation",len(tab),int(tab.donor.notna().sum()),len(m))]
