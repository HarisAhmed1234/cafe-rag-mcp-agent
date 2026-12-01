import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from client import ui_backend

@asynccontextmanager
async def fake_session():
    yield NS(list_tools=lambda:None)

def test_react_trace_and_fallback(monkeypatch):
    monkeypatch.setattr(ui_backend,'session_context',fake_session)
    async def agent(session,question,trace):
        assert question=='arbitrary question'; trace('Iteration 1: action search({})'); trace('Observation: source: faq.txt'); return 'safe excerpts'
    monkeypatch.setattr(ui_backend,'run_agent',agent)
    result=asyncio.run(ui_backend.execute('Iterative ReAct Agent','arbitrary question'))
    assert result['status']=='fallback' and 'source: faq.txt' in result['events'][1]

def test_accepted_model_answer_and_trace(monkeypatch):
    monkeypatch.setattr(ui_backend,'session_context',fake_session)
    async def agent(session,question,trace): trace('Iteration 2: final answer accepted'); return 'Answer'
    monkeypatch.setattr(ui_backend,'run_agent',agent)
    result=asyncio.run(ui_backend.execute('Iterative ReAct Agent','question'))
    assert result['status']=='model_answer' and result['answer']=='Answer'

def test_invalid_mode_and_backend_failure(monkeypatch):
    monkeypatch.setattr(ui_backend,'session_context',fake_session)
    assert asyncio.run(ui_backend.execute('invalid','question'))['status']=='error'
    @asynccontextmanager
    async def broken(): raise RuntimeError('MCP unavailable'); yield
    monkeypatch.setattr(ui_backend,'session_context',broken)
    assert 'MCP unavailable' in asyncio.run(ui_backend.execute('One-Shot RAG','question'))['answer']

def test_oneshot_calls_existing_backend(monkeypatch):
    class Session:
        async def list_tools(self): return NS(tools=[])
    @asynccontextmanager
    async def session(): yield Session()
    monkeypatch.setattr(ui_backend,'session_context',session)
    monkeypatch.setattr(ui_backend,'call_llm',lambda question,tools: {'message':{}})
    async def answer(session,question,decision,log):
        log('MCP observation: source: faq.txt distance: 0.2'); return 'Not established.'
    monkeypatch.setattr(ui_backend,'answer_with_retrieval',answer)
    result=asyncio.run(ui_backend.execute('One-Shot RAG','question'))
    assert result['status']=='model_answer' and 'distance' in result['events'][0]

def test_model_failure_is_not_labeled_as_answer(monkeypatch):
    monkeypatch.setattr(ui_backend,'session_context',fake_session)
    async def agent(session,question,trace):
        trace('Model request failed: ConnectionError: Ollama unavailable')
        return 'Stopped without evidence.'
    monkeypatch.setattr(ui_backend,'run_agent',agent)
    result=asyncio.run(ui_backend.execute('Iterative ReAct Agent','question'))
    assert result['status']=='error'
    assert 'Ollama unavailable' in result['events'][0]

def test_oneshot_missing_evidence_is_fallback(monkeypatch):
    class Session:
        async def list_tools(self): return NS(tools=[])
    @asynccontextmanager
    async def session(): yield Session()
    monkeypatch.setattr(ui_backend,'session_context',session)
    monkeypatch.setattr(ui_backend,'call_llm',lambda question,tools:{'message':{}})
    async def answer(session,question,decision,log): return 'I could not retrieve supporting information, so I cannot establish an answer.'
    monkeypatch.setattr(ui_backend,'answer_with_retrieval',answer)
    assert asyncio.run(ui_backend.execute('One-Shot RAG','question'))['status']=='fallback'

def test_streamlit_mode_and_question_widget(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    async def fake_execute(mode, question):
        assert mode == 'Iterative ReAct Agent' and question == 'My own question'
        return {'status':'model_answer','answer':'Answer','events':[]}
    monkeypatch.setattr(ui_backend, 'execute', fake_execute)
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'streamlit_app.py')).run(timeout=30)
    assert not app.exception
    assert app.selectbox[1].options == ['One-Shot RAG','Iterative ReAct Agent']
    app.selectbox[1].select('Iterative ReAct Agent')
    app.text_area[0].input('My own question')
    app.button(key='FormSubmitter:ask-Submit').click()
    app.run(timeout=30)
    assert not app.exception and app.text_area[0].value == 'My own question'

def test_react_cli_entrypoint_remains_callable(monkeypatch):
    import asyncio
    import runpy
    calls=[]
    def fake_run(coro):
        calls.append(coro)
        coro.close()
    monkeypatch.setattr(asyncio, 'run', fake_run)
    runpy.run_module('client.react_agent',run_name='__main__')
    assert len(calls)==1

def test_diagnostics_do_not_mark_empty_documents_ready(monkeypatch):
    import chromadb
    import ollama
    class Client:
        def get_collection(self,name): return NS(count=lambda: 3)
        def close(self): pass
    class Session:
        async def list_tools(self): return NS(tools=[NS(name='search',description='Search',input_schema={'type':'object'})])
        async def call_tool(self,name,args): return NS(is_error=False,content=[NS(text='')])
    @asynccontextmanager
    async def session(): yield Session()
    monkeypatch.setattr(ui_backend,'session_context',session)
    monkeypatch.setattr(chromadb,'PersistentClient',lambda **kw:Client())
    monkeypatch.setattr(ollama,'Client',lambda **kw:NS(list=lambda: []))
    state=asyncio.run(ui_backend.inspect_backend())
    assert state['ollama'] and state['mcp'] and not state['chroma']
    assert state['tools'][0]['name']=='search'

def test_nested_async_errors_are_actionable():
    from client.ui_backend import describe_error
    error=ExceptionGroup('task group',[RuntimeError('Ollama unavailable')])
    assert 'Ollama unavailable' in describe_error(error)
