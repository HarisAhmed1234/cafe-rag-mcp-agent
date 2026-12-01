from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from fastapi.testclient import TestClient
from client import api

class FakeSession:
    async def list_tools(self): return NS(tools=[NS(name='search',description='search',input_schema={'type':'object'})])
    async def call_tool(self,name,args):
        text={'list_documents':'faq.txt\nmenu_food.txt','get_document':'Dogs are welcome.'}[name]
        return NS(is_error=False,content=[NS(text=text)])

@asynccontextmanager
async def session(): yield FakeSession()

def test_discovery_and_documents(monkeypatch):
    monkeypatch.setattr(api.ui_backend,'session_context',session)
    client=TestClient(api.app)
    assert client.get('/api/health').json()=={'status':'ok'}
    assert client.get('/api/tools').json()['tools'][0]['input_schema']=={'type':'object'}
    assert client.get('/api/documents').json()['documents']==['faq.txt','menu_food.txt']
    assert client.get('/api/documents/faq.txt').json()['content']=='Dogs are welcome.'
    assert client.get('/api/documents/wrong.pdf').status_code==400

def test_chat_passes_through_real_adapter_contract(monkeypatch):
    calls=[]
    async def execute(mode,question):
        calls.append((mode,question))
        return {'answer':'Answer','status':'model_answer','events':['Iteration 1: action search({"query":"hours"})','Observation: [1] source: hours_access.txt (distance: 0.13)\nFriday closes at 22:00.','Iteration 2: final answer accepted']}
    monkeypatch.setattr(api.ui_backend,'execute',execute)
    client=TestClient(api.app)
    for mode,expected in [('rag','One-Shot RAG'),('react','Iterative ReAct Agent')]:
        response=client.post('/api/chat',json={'mode':mode,'question':'Friday?'})
        assert response.status_code==200
        data=response.json()
        assert data['origin']=='model_answer' and data['sources'][0]['filename']=='hours_access.txt'
        assert data['sources'][0]['distance']==0.13 and data['sources'][0]['text']=='Friday closes at 22:00.'
        assert data['events'][0]['iteration']==1 and data['events'][0]['kind']=='action'
        assert data['events'][0]['tool']=='search' and data['events'][0]['arguments']=={'query':'hours'}
        assert calls[-1]==(expected,'Friday?')
    assert client.post('/api/chat',json={'mode':'bad','question':'x'}).status_code==422
    assert client.post('/api/chat',json={'mode':'rag','question':'  '}).status_code==422

def test_service_unavailable_and_fallback(monkeypatch):
    @asynccontextmanager
    async def broken(): raise RuntimeError('offline'); yield
    monkeypatch.setattr(api.ui_backend,'session_context',broken)
    client=TestClient(api.app)
    assert client.get('/api/tools').status_code==503
    async def execute(mode,question): return {'answer':'Service unavailable','status':'error','events':['Model request failed: offline']}
    monkeypatch.setattr(api.ui_backend,'execute',execute)
    response=client.post('/api/chat',json={'mode':'react','question':'hello'})
    assert response.json()['origin']=='error'

def test_diagnostics_response(monkeypatch):
    async def inspect(): return {'ollama':False,'mcp':True,'chroma':False,'model':'qwen3:14b','model_available':False,'tools':[],'errors':['Ollama unavailable']}
    monkeypatch.setattr(api.ui_backend,'inspect_backend',inspect)
    data=TestClient(api.app).get('/api/diagnostics').json()
    assert not data['ollama'] and data['mcp'] and data['errors']

def test_cors_restricted():
    client=TestClient(api.app)
    good=client.options('/api/chat',headers={'Origin':'http://localhost:5173','Access-Control-Request-Method':'POST'})
    bad=client.options('/api/chat',headers={'Origin':'https://outside.example','Access-Control-Request-Method':'POST'})
    assert good.status_code==200 and bad.status_code==400
