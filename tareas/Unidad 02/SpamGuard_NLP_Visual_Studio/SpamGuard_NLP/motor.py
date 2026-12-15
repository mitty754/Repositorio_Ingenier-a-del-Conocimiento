"""Transfer learning: GloVe fijo + regresión logística. Parte 3 del notebook."""
import io
import os
import re
import zipfile
from pathlib import Path
from urllib.request import urlopen, Request
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'SMSSpamCollection'
CACHE = ROOT / 'modelos' / 'clasificadores.joblib'
MODEL = 'glove-wiki-gigaword-100'
URL = 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip'
DIM = 100
SEED = 42


def tokenizar(texto):
    # No aplicar stemming: GloVe utiliza palabras completas. Conservar negaciones.
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", texto.lower())


def documento_a_vector(tokens, embeddings, dim=DIM):
    conocidos = [embeddings[t] for t in tokens if t in embeddings]
    return np.mean(conocidos, axis=0, dtype=np.float32) if conocidos else np.zeros(dim, dtype=np.float32)


def cargar_dataset():
    if not DATA.exists():
        print('Descargando SMS Spam Collection (UCI)...', flush=True)
        with urlopen(Request(URL, headers={'User-Agent':'SpamGuard-academic/1.0'}), timeout=90) as r:
            with zipfile.ZipFile(io.BytesIO(r.read())) as z:
                nombre = next(n for n in z.namelist() if n.rsplit('/',1)[-1] == 'SMSSpamCollection')
                DATA.parent.mkdir(exist_ok=True)
                DATA.write_bytes(z.read(nombre))
    textos = {}
    bruto = {'ham':0,'spam':0}
    for linea in DATA.read_text(encoding='utf-8', errors='replace').splitlines():
        etiqueta, sep, texto = linea.partition('\t')
        if not sep or etiqueta not in bruto or not texto.strip():
            continue
        bruto[etiqueta] += 1
        clave = ' '.join(tokenizar(texto))
        if clave:
            textos.setdefault(clave, set()).add(etiqueta)
    # Eliminar duplicados normalizados y conflictos para evitar fuga entre train/test.
    pares = [(t, int(next(iter(e)) == 'spam')) for t,e in textos.items() if len(e)==1]
    if not pares:
        raise ValueError('Dataset vacío o inválido.')
    x,y = zip(*pares)
    return list(x), np.array(y), bruto


def metricas(y, p):
    return {'accuracy':float(accuracy_score(y,p)), 'f1':float(f1_score(y,p,zero_division=0)),
            'f1_weighted':float(f1_score(y,p,average='weighted',zero_division=0)),
            'precision':float(precision_score(y,p,zero_division=0)), 'recall':float(recall_score(y,p,zero_division=0)),
            'matrix':confusion_matrix(y,p,labels=[0,1]).tolist()}


def entrenar(embeddings, textos, y, bruto):
    indices = np.arange(len(y))
    tr, te = train_test_split(indices, test_size=.25, random_state=SEED, stratify=y)
    docs = [tokenizar(t) for t in textos]
    X = np.stack([documento_a_vector(t, embeddings) for t in docs])
    glove = LogisticRegression(max_iter=1000, random_state=SEED, class_weight='balanced')
    glove.fit(X[tr],y[tr])
    # Ajustar TF-IDF exclusivamente con entrenamiento, no con datos de prueba.
    tfidf = TfidfVectorizer(max_features=5000, tokenizer=tokenizar, token_pattern=None, lowercase=False)
    Xt = tfidf.fit_transform([textos[i] for i in tr])
    Xte = tfidf.transform([textos[i] for i in te])
    base = LogisticRegression(max_iter=1000, random_state=SEED, class_weight='balanced')
    base.fit(Xt,y[tr])
    stats = {'raw':bruto,'total':len(y),'ham':int((y==0).sum()),'spam':int((y==1).sum()),
             'train':len(tr),'test':len(te),'dimensions':DIM,'tfidf_dimensions':len(tfidf.vocabulary_),
             'vocab':len(embeddings),'glove':metricas(y[te],glove.predict(X[te])),
             'tfidf':metricas(y[te],base.predict(Xte)),
             'majority_accuracy':float(max((y[te]==0).mean(),(y[te]==1).mean()))}
    return {'glove':glove,'tfidf':tfidf,'baseline':base,'stats':stats}


def preparar(reentrenar=False):
    os.environ.setdefault('GENSIM_DATA_DIR',str(ROOT/'modelos'/'gensim'))
    (ROOT/'modelos'/'gensim').mkdir(parents=True,exist_ok=True)
    import gensim.downloader as api
    print('Cargando GloVe 100d (primera vez: descarga aproximada de 128 MiB)...',flush=True)
    embeddings = api.load(MODEL)
    if embeddings.vector_size != DIM:
        raise ValueError('Dimensión inesperada de GloVe.')
    if CACHE.exists() and not reentrenar:
        print('Cargando clasificadores entrenados localmente...',flush=True)
        bundle = joblib.load(CACHE)
    else:
        textos,y,bruto = cargar_dataset()
        print(f'Entrenando y evaluando con {len(y)} mensajes únicos...',flush=True)
        bundle = entrenar(embeddings,textos,y,bruto)
        CACHE.parent.mkdir(exist_ok=True)
        temporal = CACHE.with_suffix('.tmp')
        joblib.dump(bundle,temporal)
        temporal.replace(CACHE)
    return embeddings,bundle


def analizar(texto, embeddings, bundle):
    tokens = tokenizar(texto)
    conocidos = [t for t in tokens if t in embeddings]
    desconocidos = [t for t in tokens if t not in embeddings]
    if not conocidos:
        return {'error':'No hay palabras reconocidas por GloVe. Escribe un mensaje en inglés.'}
    vector = documento_a_vector(tokens,embeddings)
    probs = bundle['glove'].predict_proba(vector.reshape(1,-1))[0]
    p = float(probs[list(bundle['glove'].classes_).index(1)])
    base = bundle['baseline']; xt = bundle['tfidf'].transform([texto])
    pb = float(base.predict_proba(xt)[0,list(base.classes_).index(1)])
    return {'label':'SPAM' if p>=.5 else 'HAM','spam':p,'ham':1-p,'baseline_spam':pb,
            'tokens':tokens,'known':conocidos,'unknown':desconocidos,'coverage':len(conocidos)/len(tokens),
            'vector':vector[:12].tolist(),'dimensions':len(vector),
            'warning': 'Cobertura baja: interpreta el resultado con cautela.' if len(conocidos)/len(tokens)<.6 else ''}
