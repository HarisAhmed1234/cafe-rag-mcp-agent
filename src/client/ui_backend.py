"""Callable UI adapter around the existing MCP client and explicit agent."""
import asyncio
import os
import sys
from contextlib import asynccontextmanager
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from client.main import answer_with_retrieval, call_llm, mcp_tools_to_ollama_format
from client.react_agent import run_agent

@asynccontextmanager
async def session_context():
    params = StdioServerParameters(command=sys.executable, args=['-m','server.main'], env=dict(os.environ))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session

async def inspect_backend():
    import ollama
    from server.config import CONFIG
    state={'model':CONFIG['ollama_model'], 'ollama':False, 'mcp':False, 'chroma':False, 'tools':[], 'errors':[], 'model_available':False}
    try:
        models = await asyncio.wait_for(asyncio.to_thread(ollama.Client(timeout=6).list), timeout=8)
        state['ollama']=True
        names = [getattr(item, 'model', '') for item in getattr(models, "models", [])]
        state['model_available'] = CONFIG['ollama_model'] in names or (':' not in CONFIG['ollama_model'] and CONFIG['ollama_model'] + ':latest' in names)
    except Exception as exc: state['errors'].append('Ollama: '+str(exc))
    try:
        async def check():
            async with session_context() as session:
                state['mcp']=True
                state['tools']=[{'name':t.name,'description':t.description or '', 'input_schema':t.input_schema} for t in (await session.list_tools()).tools]
                result=await session.call_tool('list_documents', {})
                import chromadb
                db=chromadb.PersistentClient(path=str(CONFIG['chroma_path']))
                try:
                    state['chroma']=not result.is_error and any(getattr(block, 'text', '').strip() for block in result.content) and db.get_collection('sections').count() > 0
                finally:
                    db.close()
                if not state['chroma']: state['errors'].append('ChromaDB: document lookup or section index is empty; build the index.')
        await asyncio.wait_for(check(), timeout=60)
    except Exception as exc: state['errors'].append('MCP/ChromaDB: '+str(exc))
    return state

def describe_error(exc):
    """Unwrap async task groups so users see the underlying service error."""
    nested = getattr(exc, 'exceptions', ())
    if nested:
        return '; '.join(describe_error(item) for item in nested)
    return f"{type(exc).__name__}: {str(exc) or 'No details available'}"

async def execute(mode, question, observer=None):
    events=[]
    def record(message):
        events.append(message)
        if observer: observer(message)
    try:
        async def work():
            async with session_context() as session:
                if mode == 'Iterative ReAct Agent':
                    answer=await run_agent(session, question, trace=record)
                    status='model_answer' if any('final answer accepted' in e for e in events) else ('error' if any('Model request failed:' in e for e in events) else 'fallback')
                elif mode == 'One-Shot RAG':
                    tools=mcp_tools_to_ollama_format((await session.list_tools()).tools)
                    decision=await asyncio.to_thread(call_llm,question,tools)
                    answer=await answer_with_retrieval(session,question,decision,log=record)
                    status=('error' if any('Retrieval or generation error:' in e for e in events) else 'fallback') if answer.startswith('I could not retrieve supporting information') else 'model_answer'
                else: raise ValueError('Unknown mode')
                return {'answer':answer,'status':status,'events':events}
        return await asyncio.wait_for(work(),timeout=900)
    except Exception as exc:
        return {'answer':describe_error(exc),'status':'error','events':events}

