"""Local-only FastAPI bridge to the existing MCP/RAG client."""
import ast
import json
import re
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from client import ui_backend

app = FastAPI(title='Wandering Kettle local API')
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173','http://127.0.0.1:5173'], allow_methods=['GET','POST'], allow_headers=['Content-Type'])

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: Literal['rag','react']

def parse_events(events):
    """Keep exact backend messages, adding presentation metadata only."""
    result=[]; sources=[]; iteration=None
    for raw in events:
        match=re.match(r'Iteration (\d+):',raw)
        if match: iteration=int(match.group(1))
        lower=raw.lower()
        kind=('observation' if lower.startswith(('observation:', 'mcp observation:')) else
              'rejection' if 'rejected' in lower or 'deferred' in lower else
              'action' if 'action' in lower or 'tool call' in lower else
              'review' if 'evidence review:' in lower else 'decision')
        event={'iteration':iteration,'kind':kind,'text':raw}
        action=re.search(r'(?:action|MCP action):?\s+([\w-]+)\((.*)\)',raw,re.I | re.S)
        if action:
            event['tool']=action.group(1)
            try:
                event['arguments']=json.loads(action.group(2))
            except (ValueError, TypeError):
                try: event['arguments']=ast.literal_eval(action.group(2))
                except (ValueError, SyntaxError): event['arguments']=None
        result.append(event)
        if kind == 'observation':
            raw = re.sub(r'^(?:MCP )?[Oo]bservation:\s*', '', raw)
            for hit in re.finditer(r'(?ms)^\[(\d+)\] source:\s*([^\s(]+)(?:\s*\(distance:\s*([0-9.]+)\))?\s*\n(.*?)(?=^\[\d+\] source:|\Z)',raw):
                sources.append({'filename':hit.group(2),'distance':float(hit.group(3)) if hit.group(3) else None,'text':hit.group(4).strip()})
            if not re.search(r'(?m)^\[\d+\] source:',raw):
                hit=re.search(r'(?s)source:\s*([^\s]+\.txt)\s*\n(.*)',raw)
                if hit: sources.append({'filename':hit.group(1),'distance':None,'text':hit.group(2).strip()})
    return result,sources

@app.get('/api/health')
async def health():
    return {'status':'ok'}

@app.get('/api/diagnostics')
async def diagnostics():
    return await ui_backend.inspect_backend()

@app.get('/api/tools')
async def tools():
    try:
        async with ui_backend.session_context() as session:
            return {'tools':[{'name':t.name,'description':t.description or '', 'input_schema':t.input_schema} for t in (await session.list_tools()).tools]}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f'MCP server unavailable: {exc}') from exc

@app.get('/api/documents')
async def documents():
    try:
        async with ui_backend.session_context() as session:
            result=await session.call_tool('list_documents', {})
            if result.is_error: raise RuntimeError('MCP document listing failed')
            text='\n'.join(getattr(b,'text','') for b in result.content)
            return {'documents':[line.strip() for line in text.splitlines() if line.strip()]}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f'Documents unavailable: {exc}') from exc

@app.get('/api/documents/{name}')
async def document(name: str):
    if not re.fullmatch(r'[\w-]+\.txt',name): raise HTTPException(status_code=400,detail='Invalid document name')
    try:
        async with ui_backend.session_context() as session:
            result=await session.call_tool('get_document', {'name':name})
            text='\n'.join(getattr(b,'text','') for b in result.content)
            if result.is_error: raise RuntimeError(text or 'MCP tool failed')
            if text.startswith('There is no document named'): raise HTTPException(status_code=404,detail=text)
            return {'name':name,'content':text}
    except HTTPException: raise
    except Exception as exc: raise HTTPException(status_code=503,detail=f'Document unavailable: {exc}') from exc

@app.post('/api/chat')
async def chat(body: Question):
    question=body.question.strip()
    if not question: raise HTTPException(status_code=422,detail='Enter a question')
    result=await ui_backend.execute('One-Shot RAG' if body.mode=='rag' else 'Iterative ReAct Agent',question)
    events,sources=parse_events(result['events'])
    return {'answer':result['answer'],'origin':result['status'],'events':events,'sources':sources}
