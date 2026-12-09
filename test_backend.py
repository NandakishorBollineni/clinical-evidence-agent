from fastapi.testclient import TestClient
from backend import app, corpus, build_graph, Claim

client=TestClient(app)
def test_health():
    r=client.get('/api/health'); assert r.status_code==200; assert r.json()['documents']==24
def test_retrieval():
    r=client.post('/api/research',json={'query':'pneumonia','generate':False}); assert r.status_code==200; a=r.json(); assert a['mode']=='extractive' and a['sources'] and a['citation_verified']
def test_abstain():
    r=client.post('/api/research',json={'query':'zzzznonexistentxyz','generate':False}); assert r.json()['mode']=='abstained' and not r.json()['sources']
def test_validation(): assert client.post('/api/research',json={'query':'x'}).status_code==422
def test_swagger(): assert client.get('/docs').status_code==200 and '/api/research' in client.get('/openapi.json').json()['paths']
def test_graph_valid_mock_generation():
    def mock(q,s): return [Claim(text='An evidence-linked test claim.',source_id=s[0].id,supporting_quote=s[0].excerpts[0])]
    r=build_graph(corpus,mock).invoke({'query':'pneumonia','top_k':5,'generate':True}); assert r['mode']=='generative' and len(r['claims'])==1
def test_graph_bad_citation():
    def mock(q,s): return [Claim(text='Unsupported.',source_id='FAKE',supporting_quote='fake')]
    r=build_graph(corpus,mock).invoke({'query':'pneumonia','top_k':5,'generate':True}); assert r['mode']=='extractive' and not r['claims']
def test_graph_unavailable_llm():
    def mock(q,s): raise RuntimeError('no key')
    r=build_graph(corpus,mock).invoke({'query':'pneumonia','top_k':5,'generate':True}); assert r['mode']=='extractive' and r['sources']
def test_frontend():
    r=client.get('/'); assert r.status_code==200 and 'EvidenceLens 2.0' in r.text and '/api/research' in r.text
def test_gemini_adapter_contract(monkeypatch):
    import json, httpx, backend
    s=corpus.search('pneumonia',1)[0]
    def fake_post(url,headers,json,timeout):
        assert url.endswith(':generateContent') and headers['x-goog-api-key']=='test-only-not-real'
        assert s.id in str(json['contents'])
        body={'candidates':[{'content':{'parts':[{'text':__import__('json').dumps({'claims':[{'text':'Test claim','source_id':s.id,'supporting_quote':s.excerpts[0]}]})}]}}]}
        return httpx.Response(200,json=body,request=httpx.Request('POST',url))
    monkeypatch.setenv('GEMINI_API_KEY','test-only-not-real'); monkeypatch.setattr(backend.httpx,'post',fake_post)
    claims=backend.gemini('pneumonia',[s]); assert claims[0].source_id==s.id
